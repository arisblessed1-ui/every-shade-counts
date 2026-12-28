"""
app.py: the Every Shade Counts website
======================================
A simple website, made with Streamlit, that lets anyone take or upload a
photo of the calibration card on skin and get a jaundice screening result.

It uses the same math as the Colab notebook (jaundice_tools.py), plus two
small files you make in Colab:
  reference.json  the true colors of YOUR printed card
  model.json      the numbers your phantom experiment taught the model
"""

import os

import numpy as np
import streamlit as st

import jaundice_tools as jt

# ---------------------------------------------------------------------------
# Page setup: the title in the browser tab and the layout
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Every Shade Counts", page_icon="🌈", layout="centered")

# A little extra styling (CSS) for the result box. Change the colors here
# if you want a different look.
st.markdown("""
<style>
.result {padding: 1.2rem 1.4rem; border-radius: 14px; margin: 0.6rem 0 1rem 0;
         font-size: 1.5rem; font-weight: 700; color: #1d1d1d;}
.low     {background: #dff3df;}
.monitor {background: #fff1c7;}
.doctor  {background: #ffd9d6;}
.swatch  {height: 70px; border-radius: 10px; border: 1px solid #ccc;}
.small   {font-size: 0.85rem; color: #666;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load the reference colors and the model, if they have been uploaded
# ---------------------------------------------------------------------------
if os.path.exists("reference.json"):
    reference = jt.load_reference("reference.json")
    reference_note = "Using the measured colors of the printed card."
else:
    reference = jt.DESIGN_COLORS
    reference_note = ("Using the designed card colors. Upload reference.json "
                      "from Colab for better accuracy.")

model = jt.load_model("model.json") if os.path.exists("model.json") else None

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Every Shade Counts")
st.subheader("A skin tone fair jaundice screener using a phone and a paper card")

st.warning("**Science fair prototype.** Tested only on gelatin skin models. "
           "This is not a medical device. Never use it to make decisions about "
           "a real baby. If you are worried about jaundice, see a doctor.")

with st.expander("How it works"):
    st.markdown("""
1. **Fix the light.** The card's 14 squares have known colors. The app sees how
   the room's light changed them and undoes that change for the whole photo.
2. **Read the skin.** It looks only at the skin showing through the card's window.
3. **Measure skin tone and yellow.** Lightness tells the skin tone. Missing blue
   light tells how yellow the skin is, because bilirubin soaks up blue light.
4. **Be fair to every skin tone.** Darker skin hides some yellow, so the model
   adjusts for lightness before giving a level.
""")

# ---------------------------------------------------------------------------
# Get a photo: take one with the camera, or upload one
# ---------------------------------------------------------------------------
tab_upload, tab_camera = st.tabs(["Upload a photo", "Use the camera"])
with tab_upload:
    uploaded = st.file_uploader("Photo of the card on the skin",
                                type=["jpg", "jpeg", "png", "heic"])
    st.markdown('<p class="small">On a phone, tap Browse and choose the camera '
                'for the sharpest photo.</p>', unsafe_allow_html=True)
with tab_camera:
    snapped = st.camera_input("Hold the whole card in view, flat and in focus")

photo = uploaded or snapped

# ---------------------------------------------------------------------------
# Run the screener
# ---------------------------------------------------------------------------
res = None
if photo is not None:
    try:
        with st.spinner("Finding the card and correcting the light..."):
            img = jt.load_image(photo)
            res = jt.measure_photo(img, reference)
    except ValueError as err:
        # Show the problem but keep the rest of the page (the sections below)
        st.error(f"Could not read this photo. {err}")

if res is not None:
    # Photo quality check: how well did the card correction fit?
    if res["card_error"] > 6:
        st.info("The card colors did not match well. Try again with even light, "
                "no glare, and the card flat against the skin.")

    # The result
    if model is not None:
        drops = float(jt.predict_drops(model["coefs"], res["b"], res["L"]))
        verdict = jt.decide(drops, model["monitor_at"], model["doctor_at"])
        css = {"Low": "low", "Monitor": "monitor", "See a doctor now": "doctor"}[verdict]
        meaning = {"Low": "Normal range. Keep watching.",
                   "Monitor": "Check again in a few hours.",
                   "See a doctor now": "Get a blood test."}[verdict]
        st.markdown(f'<div class="result {css}">{verdict}<br>'
                    f'<span style="font-size:1rem;font-weight:400">{meaning}</span></div>',
                    unsafe_allow_html=True)
    else:
        st.info("No model uploaded yet, so only the measurements are shown. "
                "Train the model in Colab and upload model.json.")

    # The numbers
    c1, c2, c3 = st.columns(3)
    c1.metric("Skin lightness (L)", f"{res['L']:.1f}")
    c2.metric("Yellowness (b)", f"{res['b']:.1f}")
    if model is not None:
        c3.metric("Estimated level", f"{drops:.1f} drops")

    # Before and after color correction
    def swatch(rgb):
        r, g, b = np.clip(rgb, 0, 255).astype(int)
        return f'<div class="swatch" style="background: rgb({r},{g},{b})"></div>'

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Skin as the camera saw it**")
        st.markdown(swatch(res["skin_raw"]), unsafe_allow_html=True)
        st.caption(f"Yellowness before correction: {res['b_raw']:.1f}")
    with s2:
        st.markdown("**Skin after fixing the light**")
        st.markdown(swatch(res["skin_fixed"]), unsafe_allow_html=True)
        st.caption(f"Yellowness after correction: {res['b']:.1f}")

    with st.expander("See the flattened card"):
        st.image(res["flat"], caption="The card, found and flattened by the app",
                 use_container_width=True)
        st.caption(f"Card match error: {res['card_error']:.1f} (under 3 is very good). "
                   + reference_note)

# ---------------------------------------------------------------------------
# Project sections
# Each section folds open when clicked. Replace the text in [brackets]
# with your OWN words. Edit this file on GitHub with the pencil icon.
# ---------------------------------------------------------------------------
st.markdown("---")
st.header("About this project")

with st.expander("The problem and my goal"):
    st.markdown("""
[Write 2 or 3 sentences: what problem are you solving, and what is your goal?]
""")

with st.expander("Background"):
    st.markdown("""
[Write a short explanation: what jaundice is, why it is dangerous, why it is
missed on darker skin and in places without labs, and how your card helps.]
""")

with st.expander("How I tested it"):
    st.markdown("""
[Describe your experiment in a few sentences: the gelatin phantoms, the skin
tones, the dye levels, the lights and phones, and how many photos.]
""")

with st.expander("Results"):
    st.markdown("""
[After your experiment: write your key results here, like the error with and
without the card, and whether it was fair across skin tones.]
""")
    # To show a graph: upload the PNG to GitHub, then remove the # below
    # and change the file name to match.
    # st.image("graph_error_by_tone.png", caption="Error by skin tone")

with st.expander("Limitations and future work"):
    st.markdown("""
[List what this project can't do yet (fake skin, not tested on babies) and
what you would do next.]
""")

with st.expander("About me"):
    st.markdown("""
[Hi! I'm a 10th grader from the DMV area who loves science and medicine. Last year, I traveled to Ghana and interned at a hospital, where I saw just how many newborn babies have jaundice. That experience stuck with me, especially when I learned that jaundice can be harder to spot on darker skin and that many clinics don't have the tools to measure it. That's what inspired Every Shade Counts: a simple way to screen for jaundice using just a phone and a paper card. I wasn't a coder before this project, so I learned with the help of AI, and it's been exciting to see my idea come to life. In the future, I hope to study dermatology and keep working to make healthcare fair for every skin tone.]Hi! I'm a 10th grader from the DMV area who loves science and medicine. Last year, I traveled to Ghana and interned at a hospital, where I saw just how many newborn babies have jaundice. That experience stuck with me, especially when I learned that jaundice can be harder to spot on darker skin and that many clinics don't have the tools to measure it. That's what inspired Every Shade Counts: a simple way to screen for jaundice using just a phone and a paper card. I wasn't a coder before this project, so I learned with the help of AI, and it's been exciting to see my idea come to life. In the future, I hope to study dermatology and keep working to make healthcare fair for every skin tone.
""")

st.markdown("---")
st.markdown('<p class="small">Made for a science fair project. Code written with '
            'help from an AI assistant, then tested and validated by the student.</p>',
            unsafe_allow_html=True)
