import gradio as gr
import joblib
model = joblib.load("model.pkl")
cv = joblib.load("cv.pkl")

def predict(headline):
    return(model.predict(cv.transform([headline]))[0])

demo = gr.Interface(fn=predict, inputs="text", outputs="text")

demo.launch(server_name="0.0.0.0")
