import gradio as gr
from PIL import Image

def predict(image):
    image = val_transform(image).unsqueeze(0)
    output = model(image)
    pred = torch.argmax(output).item()
    return pred

interface = gr.Interface(
    fn=predict,
    inputs="image",
    outputs="label"
)

interface.launch()