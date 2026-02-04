import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

st.title("🖼️ AI Image Description Generator")
st.write("Upload an image and get an AI-generated description!")

@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model

processor, model = load_model()

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    with st.spinner('Generating description...'):
        inputs = processor(image, return_tensors="pt")
        out = model.generate(**inputs, max_length=50)
        description = processor.decode(out[0], skip_special_tokens=True)
    
    st.success("Description:")
    st.write(f"**{description}**")
