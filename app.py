import streamlit as st
from pathlib import Path
import pandas as pd
import pickle
import textwrap
import joblib
import csv
from datetime import datetime

# =========================================================
# LOAD TRAINED ML MODEL
# =========================================================

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "phishing_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

ml_model = None
tfidf_vectorizer = None

if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
    try:
        ml_model = joblib.load(MODEL_PATH)
        tfidf_vectorizer = joblib.load(VECTORIZER_PATH)
    except Exception as e:
        st.warning(f"ML model could not be loaded: {e}")
else:
    st.warning(
        "Trained ML model files were not found in the models folder."
    )

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Phishing Awareness Study",
    page_icon="🛡️",
    layout="wide"
)

# =========================================================
# LOAD CSS
# =========================================================

css_path = Path(__file__).parent / "style.css"

if css_path.exists():
    css = css_path.read_text(encoding="utf-8")
    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )

# =========================================================
# SAVE COMPLETED ASSESSMENT
# =========================================================

def save_assessment_results(answers, human_score, ml_score):
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    results_file = results_dir / "assessment_results.csv"
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    completed_at = datetime.now().isoformat(timespec="seconds")

    rows = []
    for i, result in enumerate(answers, 1):
        rows.append({
            "session_id": session_id,
            "completed_at": completed_at,
            "email_number": i,
            "human_decision": result.get("answer"),
            "correct_answer": result.get("correct_answer"),
            "human_correct": result.get("correct"),
            "ml_prediction": result.get("ml_prediction"),
            "ml_confidence": result.get("ml_confidence"),
            "ml_correct": result.get("ml_correct")
        })

    fieldnames = list(rows[0].keys()) if rows else []

    write_header = not results_file.exists()

    with results_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    print(f"Assessment results saved to: {results_file}")

    return session_id


# =========================================================
# ML PREDICTION HELPER
# =========================================================

def get_ml_prediction(email_text):
    """Predict phishing/legitimate using the trained Random Forest model."""
    if ml_model is None or tfidf_vectorizer is None:
        return None, None

    try:
        features = tfidf_vectorizer.transform([str(email_text)])
        prediction = int(ml_model.predict(features)[0])

        confidence = None
        if hasattr(ml_model, "predict_proba"):
            probabilities = ml_model.predict_proba(features)[0]
            confidence = float(max(probabilities))

        label = "Phishing" if prediction == 1 else "Legitimate"
        return label, confidence
    except Exception:
        return None, None


# =========================================================
# HERO
# =========================================================

st.html("""
<div class="hero">

    <div class="shield">🛡️</div>

    <div class="eyebrow">
        CYBERSECURITY RESEARCH STUDY
    </div>

    <h1>
        Phishing Awareness
        <span>Study</span>
    </h1>

    <p class="subtitle">
        AI-Assisted Phishing Email Detection and Awareness
    </p>

    <div class="tags">
        <span>🧠 Machine Learning</span>
        <span>📧 Email Detection</span>
        <span>🔐 Cybersecurity</span>
    </div>

</div>
""")

# =========================================================
# ABOUT
# =========================================================

st.html("""
<div class="card">

    <div class="section-label">
        <span>01</span>
        ABOUT THE STUDY
    </div>

    <h2>
        Understanding Phishing
        <strong>Awareness</strong>
    </h2>

    <p>
        This study investigates how effectively people identify
        phishing emails and explores the use of machine learning
        to assist with phishing email detection.
    </p>

    <p>
        You will be shown a series of simulated emails and asked
        to decide whether each email is
        <b>legitimate</b> or <b>phishing</b>.
    </p>

    <div class="safe-box">

        <div class="safe-icon">✓</div>

        <div>
            <b>Research-safe environment</b>

            <p>
                There are no real emails, links, passwords or
                financial transactions involved.
            </p>
        </div>

    </div>

</div>
""")

# =========================================================
# ACTIVITY
# =========================================================

st.html("""
<div class="card">

    <div class="section-label">
        <span>02</span>
        YOUR ACTIVITY
    </div>

    <h2>
        What you will
        <strong>do</strong>
    </h2>

    <div class="activity-grid">

        <div class="activity">
            <small>01</small>
            <h3>Review</h3>
            <p>
                Examine simulated email messages carefully.
            </p>
        </div>

        <div class="activity">
            <small>02</small>
            <h3>Decide</h3>
            <p>
                Determine whether each email is legitimate
                or phishing.
            </p>
        </div>

        <div class="activity">
            <small>03</small>
            <h3>Feedback</h3>
            <p>
                Review feedback on your answers after
                each assessment.
            </p>
        </div>

    </div>

</div>
""")

# =========================================================
# BEFORE YOU BEGIN
# =========================================================

st.html("""
<div class="card">

    <div class="section-label">
        <span>03</span>
        BEFORE YOU BEGIN
    </div>

    <h2>
        Important
        <strong>Information</strong>
    </h2>

    <div class="info">

        <span>◷</span>

        <div>
            <b>Voluntary participation</b>
            <p>
                Participation is voluntary and you may stop
                the activity at any time.
            </p>
        </div>

    </div>

    <div class="info">

        <span>🔒</span>

        <div>
            <b>Protect your information</b>
            <p>
                Please do not enter passwords, financial
                information or other sensitive personal
                information during the study.
            </p>
        </div>

    </div>

    <div class="info">

        <span>✦</span>

        <div>
            <b>Simulated research environment</b>
            <p>
                The emails used in this activity are simulated
                for research purposes.
            </p>
        </div>

    </div>

</div>
""")

# ---------------------------------------------------------
# START BUTTON + PHISHING ASSESSMENT
# ---------------------------------------------------------

if "study_started" not in st.session_state:
    st.session_state.study_started = False

if "question_index" not in st.session_state:
    st.session_state.question_index = 0

if "answers" not in st.session_state:
    st.session_state.answers = []

if "selected_answer" not in st.session_state:
    st.session_state.selected_answer = None

if "answered_index" not in st.session_state:
    st.session_state.answered_index = None

if "assessment_finished" not in st.session_state:
    st.session_state.assessment_finished = False

if "results_saved" not in st.session_state:
    st.session_state.results_saved = False


# ---------------------------------------------------------
# START STUDY
# ---------------------------------------------------------

if not st.session_state.study_started:

    start_clicked = st.button(
        "Start Study  →",
        use_container_width=False
    )

    if start_clicked:
        st.session_state.study_started = True
        st.rerun()


# ---------------------------------------------------------
# ASSESSMENT
# ---------------------------------------------------------

else:

    # Simulated research emails — 10 scenarios
    # All links are simulated, display-only research URLs. They are not clickable.
    emails = [
        {
            "subject": "Your Microsoft 365 account requires verification",
            "sender": "security-microsoft.verify@m365-account-support.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Today, 09:14 AM",
            "body": "Your Microsoft 365 account has been temporarily restricted.\n\nTo prevent permanent suspension, please verify your account within 24 hours using the secure verification process.\n\nFailure to verify may result in loss of access.",
            "link_text": "Verify my account",
            "link_url": "https://microsoft-365-security.com/account/verify?session=8F31A2",
            "answer": "Phishing",
            "reason": "The sender uses a look-alike security address, creates urgency with a 24-hour deadline, and asks the recipient to verify an account through an unfamiliar link."
        },
        {
            "subject": "Your monthly electricity statement is ready",
            "sender": "billing@northbridge-energy.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Yesterday, 04:32 PM",
            "body": "Dear Customer,\n\nYour latest electricity statement is now available. Your account balance is unchanged.\n\nYou can review your statement through the usual customer portal.\n\nThank you,\nCustomer Services",
            "link_text": "Open customer portal",
            "link_url": "https://portal.northbridge-energy.com/account/billing/statement/2026-08",
            "answer": "Legitimate",
            "reason": "The message is routine, contains no threatening language, and directs the user to a normal customer portal rather than requesting credentials or sensitive information by email."
        },
        {
            "subject": "Congratulations! You have won a £5,000 reward",
            "sender": "rewards-team@reward-notification-center.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Today, 07:51 AM",
            "body": "Congratulations!\n\nYou have been selected as the winner of a £5,000 reward.\n\nClick the link below immediately to claim your prize. Your reward will expire today.\n\nA small processing charge may apply.",
            "link_text": "Claim your reward now",
            "link_url": "https://reward-center-notification.com/winner/claim?ref=Q7K29",
            "answer": "Phishing",
            "reason": "An unexpected prize, extreme urgency, and a possible processing charge are classic social-engineering indicators. The recipient has not established any prior relationship with the sender."
        },
        {
            "subject": "Project meeting reminder — tomorrow at 10:00 AM",
            "sender": "calendar@northbridge-services.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Today, 08:05 AM",
            "body": "Hello,\n\nThis is a reminder that your project meeting is scheduled for tomorrow at 10:00 AM.\n\nPlease review the meeting agenda before attending.\n\nRegards,\nProject Team",
            "link_text": "View meeting agenda",
            "link_url": "https://calendar.northbridge-services.com/meetings/project-review/agenda",
            "answer": "Legitimate",
            "reason": "The sender and context are consistent with a routine workplace notification, and the email does not pressure the recipient to provide credentials or sensitive information."
        },
        {
            "subject": "URGENT: Your bank account will be closed",
            "sender": "alerts@secure-banking-alerts.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Today, 06:48 AM",
            "body": "URGENT ACTION REQUIRED\n\nYour bank account will be permanently closed unless you confirm your identity immediately.\n\nPlease use the secure link below to avoid closure.\n\nDo not ignore this message.",
            "link_text": "Confirm identity",
            "link_url": "https://secure-banking-alerts.com/identity/confirm?case=47291",
            "answer": "Phishing",
            "reason": "The message uses fear and urgency, claims an account will be closed, and directs the recipient to an unfamiliar verification link. A real banking message should be checked through the bank's official app or website."
        },
        {
            "subject": "Password change confirmation",
            "sender": "it-support@northbridge-it.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Yesterday, 02:16 PM",
            "body": "Your password was successfully changed.\n\nIf you made this change, no further action is required.\n\nIf you did not request this change, please contact the IT support team through the official company directory.\n\nIT Support",
            "link_text": "Open company IT directory",
            "link_url": "https://intranet.northbridge-it.com/it-support/password-change",
            "answer": "Legitimate",
            "reason": "This is a normal security notification and, importantly, it does not ask the recipient to enter a password or other sensitive information through the email."
        },
        {
            "subject": "Shared document: Annual Performance Review",
            "sender": "documents@northbridge-hr.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Today, 10:21 AM",
            "body": "Hello,\n\nA document has been shared with you for review.\n\nDocument: Annual Performance Review\nOwner: Human Resources\nAccess: Review only\n\nPlease open the document when convenient.",
            "link_text": "View shared document",
            "link_url": "https://share.northbridge-hr.com/document/hr/annual-performance-review",
            "answer": "Legitimate",
            "reason": "The message provides ordinary workplace context and does not create a deadline or request credentials. In a real environment, the recipient should still verify the sender and destination before opening a link."
        },
        {
            "subject": "Your package could not be delivered — action required",
            "sender": "delivery-update@parcel-delivery-support.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Today, 11:03 AM",
            "body": "We attempted to deliver your package but could not complete the delivery.\n\nYour parcel will be returned to the sender within 12 hours unless you confirm your delivery details.\n\nA redelivery fee may be requested.",
            "link_text": "Confirm delivery details",
            "link_url": "https://parcel-delivery-support.com/track/redelivery?tracking=PX482719",
            "answer": "Phishing",
            "reason": "The email combines a familiar delivery scenario with a short deadline and a possible fee. The sender domain is also not clearly associated with a known courier."
        },
        {
            "subject": "Security awareness training assigned to you",
            "sender": "security-awareness@northbridge-learning.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Monday, 09:00 AM",
            "body": "Hello,\n\nA new security awareness module has been assigned to your account.\n\nCompletion deadline: Friday at 5:00 PM\nEstimated time: 10 minutes\n\nPlease complete the module through the company learning portal.",
            "link_text": "Open learning portal",
            "link_url": "https://learn.northbridge-learning.com/security/training/assigned",
            "answer": "Legitimate",
            "reason": "The email contains a plausible internal training notification with a normal deadline and no request for passwords, payment, or confidential information."
        },
        {
            "subject": "Action required: unusual sign-in detected",
            "sender": "account-security@micr0soft-security-review.com",
            "to": "alex.morgan@northbridge-services.com",
            "date": "Today, 01:27 AM",
            "body": "We detected a sign-in attempt from a new device.\n\nLocation: Unknown\nDevice: Windows PC\n\nIf this was not you, secure your account immediately to prevent unauthorized access.\n\nYou must complete verification within 30 minutes.",
            "link_text": "Secure account",
            "link_url": "https://microsoft-account-review.com/security/check?request=19D4",
            "answer": "Phishing",
            "reason": "The sender uses a suspicious look-alike domain ('micr0soft'), creates a 30-minute deadline, and pushes the user toward an email-based security action instead of the official account portal."
        }
    ]


    # -----------------------------------------------------
    # FINISHED
    # -----------------------------------------------------

    if st.session_state.assessment_finished:

        st.html(
            """
            <div class="content-card">
                <div class="section-label">
                    <span class="label-number">04</span>
                    <span>ASSESSMENT COMPLETE</span>
                </div>

                <h2>
                    Your <span>Results</span>
                </h2>
            </div>
            """
        )

        total = len(st.session_state.answers)
        correct = sum(
            1 for x in st.session_state.answers
            if x["correct"]
        )

        percentage = round((correct / total) * 100)

        # ML performance across the completed assessment
        ml_results = [
            x for x in st.session_state.answers
            if x.get("ml_correct") is not None
        ]

        ml_correct = sum(
            1 for x in ml_results if x["ml_correct"]
        )

        ml_percentage = (
            round((ml_correct / len(ml_results)) * 100)
            if ml_results else None
        )

        # Save the completed assessment once.
        if not st.session_state.results_saved:
            save_assessment_results(
                st.session_state.answers,
                percentage,
                ml_percentage
            )
            st.session_state.results_saved = True

        st.html(
            f"""
            <div class="content-card">
                <div style="text-align:center; padding:25px;">
                    <div style="
                        font-size:52px;
                        font-weight:800;
                        color:#2563eb;
                    ">
                        {percentage}%
                    </div>

                    <h3>
                        {correct} out of {total} emails identified correctly
                    </h3>

                    <p>
                        Thank you for participating in the phishing
                        awareness study.
                    </p>
                </div>
            </div>
            """
        )

        if ml_percentage is not None:
            st.html(
                f"""
                <div class="content-card" style="margin-top:20px;">
                    <div class="section-label">
                        <span class="label-number">05</span>
                        <span>ML MODEL COMPARISON</span>
                    </div>

                    <div style="text-align:center; padding:15px;">
                        <div style="
                            font-size:44px;
                            font-weight:800;
                            color:#0891b2;
                        ">
                            {ml_percentage}%
                        </div>

                        <h3>ML model accuracy on these 10 assessment emails</h3>

                        <p style="color:#64748b;">
                            The trained Random Forest model correctly classified
                            {ml_correct} out of {len(ml_results)} assessment emails.
                        </p>

                        <p style="color:#64748b;font-size:13px;">
                            The model prediction was generated from the email
                            content and was not shown to the participant before
                            their answer.
                        </p>
                    </div>
                </div>
                """
            )

        st.markdown("### Assessment Summary")

        for i, result in enumerate(st.session_state.answers, 1):

            if result["correct"]:
                st.success(
                    f"Question {i}: Correct — "
                    f"{result['answer']}"
                )
            else:
                st.error(
                    f"Question {i}: Incorrect — "
                    f"Correct answer: {result['correct_answer']}"
                )

            if result.get("ml_prediction") is not None:
                st.caption(
                    f"🤖 ML prediction: {result['ml_prediction']} "
                    f"| "
                    f"Human answer: {result['answer']}"
                )

        if st.button("Restart Study"):

            st.session_state.study_started = False
            st.session_state.question_index = 0
            st.session_state.answers = []
            st.session_state.selected_answer = None
            st.session_state.answered_index = None
            st.session_state.assessment_finished = False
            st.session_state.results_saved = False

            st.rerun()


    # -----------------------------------------------------
    # CURRENT QUESTION
    # -----------------------------------------------------

    else:

        index = st.session_state.question_index
        email = emails[index]

        total_questions = len(emails)

        st.html(
            f"""
            <div class="content-card" style="padding-top:32px;">

                <div class="section-label" style="margin-bottom:18px;">
                    <span class="label-number">04</span>
                    <span>PHISHING EMAIL ASSESSMENT</span>
                </div>

                <h2 style="margin-bottom:22px;">
                    Email <span>{index + 1}</span> of {total_questions}
                </h2>

                <div style="
                    background:#ffffff;
                    border:1px solid #dbe5f1;
                    border-radius:16px;
                    overflow:hidden;
                    box-shadow:0 8px 25px rgba(37,99,235,0.06);
                ">
                    <div style="
                        background:#f8fafc;
                        border-bottom:1px solid #e2e8f0;
                        padding:18px 22px;
                    ">
                        <div style="font-size:12px;font-weight:800;letter-spacing:1px;color:#64748b;margin-bottom:7px;">FROM</div>
                        <div style="font-size:15px;font-weight:700;color:#172033;">{email["sender"]}</div>
                        <div style="font-size:13px;color:#64748b;margin-top:5px;">To: {email["to"]} &nbsp; • &nbsp; {email["date"]}</div>
                    </div>

                    <div style="padding:22px;">
                        <div style="font-size:12px;font-weight:800;letter-spacing:1px;color:#64748b;margin-bottom:7px;">SUBJECT</div>
                        <div style="font-size:21px;font-weight:800;color:#172033;margin-bottom:20px;">{email["subject"]}</div>

                        <div style="
                            background:#ffffff;
                            border:1px solid #e2e8f0;
                            border-radius:12px;
                            padding:24px;
                            color:#334155;
                            font-size:15px;
                            white-space:pre-line;
                            line-height:1.75;
                        ">{email["body"]}</div>

                        <div style="margin-top:20px;padding:14px 16px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;">
                            <div style="font-size:11px;font-weight:800;color:#64748b;letter-spacing:.8px;margin-bottom:7px;">LINK IN EMAIL</div>
                            <div style="font-size:14px;color:#2563eb;font-weight:700;text-decoration:underline;word-break:break-all;">{email["link_text"]}</div>
                            <div style="font-size:12px;color:#94a3b8;margin-top:5px;word-break:break-all;">{email["link_url"]}</div>
                        </div>
                    </div>
                </div>

            </div>
            """
        )

        st.html(
            """
            <div style="
                text-align:center;
                margin:25px 0 15px 0;
                font-size:20px;
                font-weight:700;
            ">
                What do you think?
            </div>
            """
        )

        col1, col2 = st.columns(2)

        with col1:
            phishing_clicked = st.button(
                "🚨 Phishing",
                use_container_width=True,
                key=f"phishing_{index}"
            )

        with col2:
            legitimate_clicked = st.button(
                "✓ Legitimate",
                use_container_width=True,
                key=f"legitimate_{index}"
            )

        # Persist the selected answer across Streamlit reruns.
        # Without this, clicking "Next Email" triggers a rerun and the
        # selected answer disappears, making navigation unreliable.
        if phishing_clicked:
            st.session_state.selected_answer = "Phishing"

        if legitimate_clicked:
            st.session_state.selected_answer = "Legitimate"

        selected_answer = st.session_state.selected_answer

        # ML prediction is generated from the same email text used by
        # the trained model. It is intentionally not shown before the
        # participant answers, so it does not influence the human response.
        ml_prediction, ml_confidence = get_ml_prediction(email["body"])

        # -------------------------------------------------
        # PROCESS ANSWER
        # -------------------------------------------------

        if selected_answer:

            # Record the current email only once.
            if st.session_state.answered_index != index:
                correct = selected_answer == email["answer"]

                st.session_state.answers.append(
                    {
                        "answer": selected_answer,
                        "correct_answer": email["answer"],
                        "correct": correct,
                        "reason": email["reason"],
                        "ml_prediction": ml_prediction,
                        "ml_confidence": ml_confidence,
                        "ml_correct": ml_prediction == email["answer"]
                        if ml_prediction is not None else None
                    }
                )
                st.session_state.answered_index = index
            else:
                correct = st.session_state.answers[-1]["correct"]

            if correct:
                st.success("✓ Correct!")
            else:
                st.error(
                    f"✗ Incorrect. The correct answer is "
                    f"{email['answer']}."
                )

            st.info(email["reason"])

            # -------------------------------------------------
            # AI / ML FEEDBACK
            # -------------------------------------------------
            if ml_prediction is not None:
                confidence_text = (
                    f"{ml_confidence * 100:.1f}%"
                    if ml_confidence is not None
                    else "N/A"
                )

                if ml_prediction == email["answer"]:
                    st.success(
                        f"🤖 ML model prediction: **{ml_prediction}** "
                        f"(confidence: {confidence_text})"
                    )
                else:
                    st.warning(
                        f"🤖 ML model prediction: **{ml_prediction}** "
                        f"(confidence: {confidence_text})"
                    )

            if index + 1 < total_questions:

                if st.button("Next Email  →", key=f"next_email_{index}"):
                    st.session_state.question_index += 1
                    st.session_state.selected_answer = None
                    st.session_state.answered_index = None
                    st.rerun()

            else:

                if st.button("View Final Results  →", key="final_results"):
                    st.session_state.assessment_finished = True
                    st.rerun()


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.html(
    """
    <div style="
        text-align:center;
        padding:45px 20px;
        color:#64748b;
        font-size:13px;
    ">
        <strong>Phishing Awareness Study</strong>
        &nbsp; • &nbsp;
        Cybersecurity Research Prototype
    </div>
    """
        )