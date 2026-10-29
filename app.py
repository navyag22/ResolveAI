from pathlib import Path
import os
import joblib
import pandas as pd
import streamlit as st
import database as db

st.set_page_config(page_title='ResolveAI', page_icon='🤖', layout='wide')
db.create_database()

DEPARTMENTS = {
    'Credit Card': 'Credit Card Dispute Department',
    'Bank Account': 'Account Services Department',
    'Mortgage': 'Mortgage Services Department',
    'Student Loan': 'Education Loan Services Department',
    'Vehicle Loan': 'Vehicle Finance Department',
    'Personal / Payday Loan': 'Personal Loan Services Department',
    'Money Transfer': 'Payments and Transfer Department',
    'Debt Collection': 'Debt Resolution Department',
    'Credit Reporting': 'Credit Reporting Support Department',
    'Prepaid Card': 'Prepaid Card Services Department',
    'Debt / Credit Management': 'Debt and Credit Management Department',
}

@st.cache_resource
def load_model():
    path = Path(os.environ.get('RESOLVEAI_MODEL_PATH', str(Path(__file__).parent / 'Models' / 'model1.pkl')))
    bundle = joblib.load(path)
    return bundle['model'], bundle['vectorizer']

def require_admin(token):
    actor = db.current_user(token)
    if not actor or actor['role'] != 'admin':
        st.error('Administrator access required.')
        st.stop()

def show_table(rows):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    else:
        st.info('No records to display.')

token = st.session_state.get('auth_token')
user = db.current_user(token)
if not user:
    st.session_state.pop('auth_token', None)
    st.title('ResolveAI')
    signin, signup = st.tabs(['Sign in', 'Customer signup'])
    with signin:
        st.caption('Customers and administrators sign in with their email address.')
        with st.form('signin', clear_on_submit=True):
            email = st.text_input('Email', key='signin_email')
            password = st.text_input('Password', type='password', key='signin_password')
            submitted = st.form_submit_button('Sign in')
        if submitted:
            try:
                new_token = db.login(email, password)
                if new_token:
                    st.session_state['auth_token'] = new_token
                    st.rerun()
                else:
                    st.error('Sign in failed. Check your details or try again in 15 minutes.')
            except ValueError as error:
                st.error(str(error))
    with signup:
        with st.form('signup', clear_on_submit=True):
            email = st.text_input('Email', key='signup_email')
            password = st.text_input('Password (12–128 characters)', type='password')
            confirm = st.text_input('Confirm password', type='password')
            submitted = st.form_submit_button('Create customer account')
        if submitted:
            try:
                if password != confirm:
                    raise ValueError('Passwords do not match.')
                db.signup(email, password)
                st.success('Account created. Sign in to continue.')
            except ValueError as error:
                st.error(str(error))
    st.stop()

st.sidebar.title('ResolveAI')
st.sidebar.write(f"{user['email']} ({user['role']})")
if st.sidebar.button('Sign out'):
    db.logout(token)
    st.session_state.clear()
    st.rerun()
pages = ['Home', 'Submit Complaint', 'My Complaints', 'About']
if user['role'] == 'admin':
    pages += ['Admin Dashboard', 'Customers']
page = st.sidebar.radio('Navigation', pages)

try:
    if page == 'Home':
        st.title('🤖 ResolveAI')
        st.subheader('Intelligent Consumer Complaint Classification & Routing')
        st.write('Submit an issue and sub-issue to classify your complaint and route it to a department.')
        st.info('Track your submissions in My Complaints.')
    elif page == 'Submit Complaint':
        st.title('Submit Consumer Complaint')
        with st.form('complaint', clear_on_submit=True):
            issue = st.text_area('Issue', max_chars=10000)
            sub_issue = st.text_area('Sub-issue', max_chars=10000)
            submitted = st.form_submit_button('Analyse & Route Complaint')
        if submitted:
            if not issue.strip():
                st.warning('Enter an issue.')
            else:
                try:
                    model, vectorizer = load_model()
                except (OSError, KeyError, ValueError, ImportError):
                    st.error('The model could not be loaded. Ask the administrator to check Models/model1.pkl and its training dependencies.')
                    st.stop()
                features = vectorizer.transform([f'Issue: {issue.strip()} | Sub-issue: {sub_issue.strip()}'])
                category = str(model.predict(features)[0])
                probabilities = model.predict_proba(features)[0]
                scores = dict(zip(map(str, model.classes_), probabilities))
                confidence = float(scores[category]) * 100
                department = DEPARTMENTS.get(category, 'General Customer Support')
                complaint_id = db.save_complaint(token, issue, sub_issue, category, department, confidence)
                st.success(f'Complaint #{complaint_id} registered. Status: New')
                a, b, c = st.columns(3)
                a.metric('Category', category)
                b.metric('Confidence', f'{confidence:.1f}%')
                c.metric('Department', department)
                st.subheader('Top Predicted Categories')
                show_table([{'Category': k, 'Confidence (%)': round(float(v)*100, 2)} for k,v in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:3]])
    elif page == 'My Complaints':
        st.title('My Complaints')
        show_table(db.get_complaints(token))
    elif page == 'Admin Dashboard':
        require_admin(token)
        st.title('Complaint Dashboard')
        rows = db.get_complaints(token, all_customers=True)
        if rows:
            frame = pd.DataFrame(rows)
            a, b, c = st.columns(3)
            a.metric('Total Complaints', len(rows))
            b.metric('Complaint Categories', frame.predicted_category.nunique())
            average = pd.to_numeric(frame.confidence, errors='coerce').mean()
            c.metric('Average Confidence', f'{average:.1f}%')
            st.bar_chart(frame.predicted_category.value_counts())
            show_table(rows)
            with st.form('status'):
                selected = st.selectbox('Complaint ID', [r['id'] for r in rows])
                status = st.selectbox('New status', db.STATUSES)
                if st.form_submit_button('Update status'):
                    db.update_status(token, selected, status)
                    st.rerun()
        else:
            st.info('No complaints have been submitted.')
    elif page == 'Customers':
        require_admin(token)
        st.title('Customers')
        customers = db.list_customers(token)
        show_table(customers)
        if customers:
            labels = {r['id']: r['email'] for r in customers}
            with st.form('delete_customer'):
                selected = st.selectbox('Customer to delete', list(labels), format_func=labels.get)
                confirmed = st.checkbox('Delete this account and revoke its sessions. Keep its complaints as unowned admin records.')
                if st.form_submit_button('Delete customer'):
                    if confirmed:
                        db.delete_customer(token, selected)
                        st.rerun()
                    else:
                        st.warning('Confirm deletion first.')
    elif page == 'About':
        st.title('About ResolveAI')
        st.write('ResolveAI uses TF-IDF and Logistic Regression to classify consumer issues and route complaints to departments. Confidence is a model probability, not a guarantee.')
except PermissionError:
    st.error('Your session expired or your account no longer has access. Sign in again.')
    st.stop()
except ValueError as error:
    st.error(str(error))
