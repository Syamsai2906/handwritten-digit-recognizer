import tkinter as tk
from tkinter import *
import numpy as np
from PIL import ImageGrab, Image
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model('digit_model.h5')

# Create window
window = tk.Tk()
window.title("Handwritten Digit Recognizer")
window.resizable(0, 0)

# Canvas for drawing
canvas = tk.Canvas(window, width=280, height=280, bg='white', cursor="cross")
canvas.grid(row=0, column=0, pady=2, sticky=W, columnspan=2)

# Function to draw
def paint(event):
    x1, y1 = (event.x - 8), (event.y - 8)
    x2, y2 = (event.x + 8), (event.y + 8)
    canvas.create_oval(x1, y1, x2, y2, fill='black', outline='black')

canvas.bind("<B1-Motion>", paint)

# Clear canvas
def clear_canvas():
    canvas.delete("all")
    result_label.config(text="Draw a digit and click Predict")

# Predict digit
def predict_digit():
    x = window.winfo_rootx() + canvas.winfo_x()
    y = window.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()
    img = ImageGrab.grab().crop((x, y, x1, y1))

    img = img.convert('L').resize((28, 28))
    img_array = np.array(img)
    img_array = 255 - img_array
    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array)
    digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    result_label.config(text=f"Prediction: {digit} (Confidence: {confidence:.2f}%)")

# Buttons
btn_predict = Button(window, text="Predict", command=predict_digit, width=15, bg='lightgreen')
btn_predict.grid(row=1, column=0, pady=5, padx=5)

btn_clear = Button(window, text="Clear", command=clear_canvas, width=15, bg='lightcoral')
btn_clear.grid(row=1, column=1, pady=5, padx=5)

# Result label
result_label = Label(window, text="Draw a digit and click Predict", font=("Helvetica", 14))
result_label.grid(row=2, column=0, columnspan=2, pady=5)

window.mainloop()
