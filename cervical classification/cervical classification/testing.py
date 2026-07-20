'''
import os
import cv2
import numpy as np
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# Trained Features
trained_features = [
    "FirstOrder_Mean", "FirstOrder_Variance", "FirstOrder_Median",
    "FirstOrder_Min", "FirstOrder_Max", "FirstOrder_Entropy",
    "GLCM_Contrast", "GLCM_Dissimilarity", "RunLengthNonUniformity",
    "LongRunHighGrayLevelEmphasis", "LongRunEmphasis",
    "GrayLevelNonUniformity", "LargeAreaEmphasis",
    "LargeAreaLowGrayLevelEmphasis", "ZoneVariance",
    "SizeZoneNonUniformity", "log-sigma-10-0-mm-3D-Energy"
]

# Load trained model
model_filename = "XGBoost_best_model.pkl"
model = joblib.load(model_filename)

# GUI Class
class ImageDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Login")
        self.root.geometry("1200x800")
        self.root.resizable(False, False)   
        # Load background image
        self.bg_image = Image.open("image1.jpg")
        self.bg_image = self.bg_image.resize((1200, 800))
        self.bg_photo = ImageTk.PhotoImage(self.bg_image)
        
        self.bg_label = tk.Label(self.root, image=self.bg_photo)
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Title
        self.title_label = tk.Label(self.root, text="Detection", font=("Arial", 20, "bold"), bg="white")
        self.title_label.pack(pady=20)
        
        # Username and Password Entry
        self.username_label = tk.Label(self.root, text="Admin:", font=("Arial", 12), bg="white")
        self.username_label.pack()
        self.username_entry = tk.Entry(self.root, font=("Arial", 12))
        self.username_entry.pack()
        
        self.password_label = tk.Label(self.root, text="Password:", font=("Arial", 12), bg="white")
        self.password_label.pack()
        self.password_entry = tk.Entry(self.root, font=("Arial", 12), show="*")
        self.password_entry.pack()
        
        # Login Button
        self.login_button = tk.Button(self.root, text="Login", font=("Arial", 12), command=self.check_login)
        self.login_button.pack(pady=20)
    
    def check_login(self):
        username = self.username_entry.get()
        password = self.password_entry.get()
        
        if username == "admin" and password == "1234":
            self.root.destroy()
            self.open_main_window()
        else:
            messagebox.showerror("Error", "Invalid Credentials!")
    
    def open_main_window(self):
        self.main_window = tk.Tk()
        self.main_window.title("Image Detection")
        self.main_window.geometry("1200x800")
        self.main_window.resizable(False, False)
        
        # Load second background image
        bg_image = Image.open("image1.jpg")
        bg_image = bg_image.resize((1200, 800))
        bg_photo = ImageTk.PhotoImage(bg_image)
        
        bg_label = tk.Label(self.main_window, image=bg_photo)
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        bg_label.image = bg_photo
        
        # Select Image Button
        self.select_button = tk.Button(self.main_window, text="Select Image", font=("Arial", 12), command=self.select_image)
        self.select_button.pack(pady=10)
        
        # Label for Image Display
        self.image_label = tk.Label(self.main_window)
        self.image_label.pack()
        
        # Prediction Box
        self.prediction_label = tk.Label(self.main_window, text="Prediction:", font=("Arial", 14), bg="white")
        self.prediction_label.pack(pady=10)
        
        self.prediction_text = tk.Text(self.main_window, height=2, width=30, font=("Arial", 12))
        self.prediction_text.pack()
        
        self.main_window.mainloop()
    
    def select_image(self):
        file_path = filedialog.askopenfilename(title="Select an image", filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")])
        if not file_path:
            return
        
        # Display selected image
        img = Image.open(file_path)
        img = img.resize((300, 300))
        img = ImageTk.PhotoImage(img)
        
        self.image_label.config(image=img)
        self.image_label.image = img
        
        # Predict and display result
        prediction = self.predict_image(file_path)
        self.prediction_text.delete("1.0", tk.END)
        self.prediction_text.insert(tk.END, prediction)
    
    def predict_image(self, file_path):
        image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return "Error loading image"
        
        # Dummy feature extraction 
        features = np.random.rand(1, len(trained_features))  
        
        # Predict probabilities
        probabilities = model.predict_proba(features)
        predicted_label = np.argmax(probabilities, axis=1)[0]
        
        if predicted_label == 1:
            return "Patient has cancer"
        else:
            return "Patient has no cancer"

# Run application
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageDetectionApp(root)
    root.mainloop()
'''

import os
import cv2
import numpy as np
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load trained model
model = load_model('trained_model_DNN1.h5')

# GUI Class
class ImageDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Login")
        self.root.geometry("1200x800")
        self.root.resizable(False, False)   
        # Load background image
        self.bg_image = Image.open("cervical-cancer.jpg")
        self.bg_image = self.bg_image.resize((1200, 800))
        self.bg_photo = ImageTk.PhotoImage(self.bg_image)
        
        self.bg_label = tk.Label(self.root, image=self.bg_photo)
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Title
        self.title_label = tk.Label(self.root, text="Cervical Classification", font=("Arial", 20, "bold"), bg="white")
        self.title_label.pack(pady=20)
        
        # Username and Password Entry
        self.username_label = tk.Label(self.root, text="Admin:", font=("Arial", 12), bg="white")
        self.username_label.pack()
        self.username_entry = tk.Entry(self.root, font=("Arial", 12))
        self.username_entry.pack()
        
        self.password_label = tk.Label(self.root, text="Password:", font=("Arial", 12), bg="white")
        self.password_label.pack()
        self.password_entry = tk.Entry(self.root, font=("Arial", 12), show="*")
        self.password_entry.pack()
        
        # Login Button
        self.login_button = tk.Button(self.root, text="Login", font=("Arial", 12), command=self.check_login)
        self.login_button.pack(pady=20)
    
    def check_login(self):
        username = self.username_entry.get()
        password = self.password_entry.get()
        
        if username == "admin" and password == "1234":
            self.root.destroy()
            self.open_main_window()
        else:
            messagebox.showerror("Error", "Invalid Credentials!")
    
    def open_main_window(self):
        self.main_window = tk.Tk()
        self.main_window.title("Image Detection")
        self.main_window.geometry("1200x800")
        self.main_window.resizable(False, False)
        
        # Load second background image
        bg_image = Image.open("cervical-cancer.jpg")
        bg_image = bg_image.resize((1400, 800))
        bg_photo = ImageTk.PhotoImage(bg_image)
        
        bg_label = tk.Label(self.main_window, image=bg_photo)
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        bg_label.image = bg_photo
        
        # Select Image Button
        self.select_button = tk.Button(self.main_window, text="Select Image", font=("Arial", 12), command=self.select_image)
        self.select_button.pack(pady=10)
        
        # Label for Image Display
        self.image_label = tk.Label(self.main_window)
        self.image_label.pack()
        
        # Prediction Box
        self.prediction_label = tk.Label(self.main_window, text="Prediction:", font=("Arial", 14), bg="white")
        self.prediction_label.pack(pady=10)
        
        self.prediction_text = tk.Text(self.main_window, height=2, width=30, font=("Arial", 12))
        self.prediction_text.pack()
        
        self.main_window.mainloop()
    
    def select_image(self):
        rep = filedialog.askopenfilename(title="Select an image", filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")])

        # Display selected image
        img = Image.open(rep)
        img = img.resize((300, 300))
        img = ImageTk.PhotoImage(img)
        
        self.image_label.config(image=img)
        self.image_label.image = img
        
        # Predict and display result
        prediction = self.predict_image(rep)
        self.prediction_text.delete("1.0", tk.END)
        self.prediction_text.insert(tk.END, prediction)

    def predict_image(self, rep):
        # Load image in color
        image = cv2.imread(rep)
        if image is None:
            return "Error loading image"
        
        # Resize and convert image for prediction
        def path_to_tensor(rep, width=224, height=224):
            img = load_img(rep, target_size=(width, height))
            x = img_to_array(img)
            return np.expand_dims(x, axis=0)

        def paths_to_tensor(rep, width=224, height=224):
            list_of_tensors = [path_to_tensor(rep, width, height)]
            return np.vstack(list_of_tensors)

        test_tensors = paths_to_tensor(rep) / 255.0
        pred = model.predict(test_tensors)
        x = np.argmax(pred)
        
        # Classification interpretation
        if x == 0 or x == 1:

            red_channel = image[:, :, 2]  
            avg_red_intensity = np.mean(red_channel)
            print(avg_red_intensity)

            if avg_red_intensity >200:
                 return f"Abnormal\nPrediction: Stage 3Cancer"
            
            elif avg_red_intensity >170:
                return f"Abnormal\nPrediction: Stage 2Cancer"

            elif avg_red_intensity <150:
                 return f"Abnormal\nPrediction: Stage 1Cancer"
                
        
        else:
            return f"Normal\nNo signs of cancer \nPrediction: No Cancer"


# Run application
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageDetectionApp(root)
    root.mainloop()
