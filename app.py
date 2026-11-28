import pandas as pd
import streamlit as st

from src.predict_pipeline import load_bundle, predict_one

st.set_page_config(page_title='Patient Status Predictor', page_icon='🏥')
st.title('🏥 Patient Status Predictor')
st.write('Enter the patient details in the sidebar, then click **Predict**. '
         'The model guesses whether the patient is *Admitted*, *Under Treatment* or *Discharged*.')

_, meta = load_bundle()
categorical = meta.get('categorical', {})

st.sidebar.header('Patient details')
values = {}
for name in meta['feature_names']:
    low, high, middle = meta['feature_ranges'][name]
    label = name.replace('_', ' ').title()
    if name in categorical:
        # text columns were turned into numbers for training; show the real names here
        options = categorical[name]
        choice = st.sidebar.selectbox(label, options)
        values[name] = options.index(choice)
    elif name == 'bill_amount':
        values[name] = st.sidebar.slider(label, int(low), int(high), int(middle), 500)
    else:
        values[name] = st.sidebar.slider(label, int(low), int(high), int(middle))

if st.button('Predict', type='primary'):
    result = predict_one(values)
    st.success(f"Prediction: **{result['prediction']}**")
    st.metric('Confidence', f"{result['confidence'] * 100:.1f}%")
    st.bar_chart(pd.Series(result['probabilities'], name='Probability'))

st.caption(f"Random Forest with scaling | Test accuracy: {meta['accuracy']:.1%} "
           "(3 balanced classes, so random guessing is about 33%)")
