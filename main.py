import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import cv2
import os
import numpy as np
import csv
from datetime import datetime
import pandas as pd
import time

class AttendanceSystem:
    def __init__(self, window):
        self.window = window
        self.window.title("AI Attendance")
        self.window.state("zoomed")
        self.detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        self.cap = None
        self.is_camera_on = False
        self.face_id = None
        self.create_widgets()

    def create_widgets(self):
        header = tk.Label(
            self.window,
            text="Attendance Management System using Facial recognition",
            bg="#0d47a1",
            fg="white",
            font=('times', 30, 'bold'),
            width=55,
            height=2,
        )
        header.place(x=0, y=0)

        tk.Label(self.window, text="Enrollment Number", fg="#333333", font=('times', 15, 'bold')).place(x=200, y=150)
        self.enrollment_txt = tk.Entry(self.window, width=25, font=('times', 15))
        self.enrollment_txt.place(x=400, y=150)

        tk.Label(self.window, text="Student Name", fg="#333333", font=('times', 15, 'bold')).place(x=200, y=200)
        self.name_txt = tk.Entry(self.window, width=25, font=('times', 15))
        self.name_txt.place(x=400, y=200)

        self.close_camera_button = tk.Button(
            self.window,
            text="Close Camera",
            command=self.stop_camera,
            bg="#f44336",
            fg="white",
            font=('arial', 15, 'bold'),
            state=tk.DISABLED,
        )
        self.close_camera_button.place(x=950, y=200)

        self.take_img_button = tk.Button(
            self.window,
            text="Take Images",
            command=self.toggle_camera,
            bg="#4caf50",
            fg="white",
            font=('arial', 15, 'bold'),
        )
        self.take_img_button.place(x=200, y=300)

        self.train_img_button = tk.Button(
            self.window,
            text="Train Images",
            command=self.train_img,
            bg="#2196f3",
            fg="white",
            font=('arial', 15, 'bold'),
        )
        self.train_img_button.place(x=450, y=300)

        self.smart_att_button = tk.Button(
            self.window,
            text="Smart Attendance",
            command=self.smart_attendance_window,
            bg="#ff5722",
            fg="white",
            font=('arial', 15, 'bold'),
        )
        self.smart_att_button.place(x=700, y=300)

        self.manual_att_button = tk.Button(
            self.window,
            text="Manual Attendance",
            command=self.manual_attendance_window,
            bg="#607d8b",
            fg="white",
            font=('arial', 15, 'bold'),
        )
        self.manual_att_button.place(x=950, y=300)

        self.admin_panel_button = tk.Button(
            self.window,
            text="Admin Panel",
            command=self.admin_panel,
            bg="#9c27b0",
            fg="white",
            font=('arial', 15, 'bold'),
        )
        self.admin_panel_button.place(x=200, y=400)

    def toggle_camera(self):
        if not self.validate_inputs():
            return
        if self.is_camera_on:
            self.stop_camera()
        else:
            self.is_camera_on = True
            self.capture_images()
            self.close_camera_button.config(state=tk.NORMAL)  # Enable the Close Camera button

    def capture_images(self):
        self.cap = cv2.VideoCapture(0)
        count = 0
        if not os.path.exists("Training_Images"):
            os.makedirs("Training_Images")

        csv_file_path = "./StudentDetails/StudentDetails.csv"
        if not os.path.exists("./StudentDetails"):
            os.makedirs("./StudentDetails")

        while self.is_camera_on:
            ret, frame = self.cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
            for (x, y, w, h) in faces:
                count += 1
                image_path = f"Training_Images/{self.name_txt.get().strip()}.{self.face_id}.{count}.jpg"
                cv2.imwrite(image_path, gray[y:y+h, x:x+w])
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                if count >= 2:
                    self.update_student_details_csv(csv_file_path)
                    messagebox.showinfo("Success", "Images Captured and Details Saved Successfully!")
                    return

            cv2.imshow("Capture Images", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()

    def update_student_details_csv(self, csv_file_path):
        enrollment = self.enrollment_txt.get().strip()
        name = self.name_txt.get().strip()
        with open(csv_file_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([enrollment, name, time.strftime("%Y-%m-%d %H:%M:%S")])

    def validate_inputs(self):
        enrollment = self.enrollment_txt.get().strip()
        name = self.name_txt.get().strip()
        if not enrollment.isdigit() or not name.isalpha():
            messagebox.showerror("Error", "Please enter valid enrollment and name.")
            return False
        self.face_id = int(enrollment)
        return True

    def stop_camera(self):
        if self.cap:
            self.cap.release()
            cv2.destroyAllWindows()
        self.is_camera_on = False
        self.close_camera_button.config(state=tk.DISABLED)

    def train_img(self):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces, ids = self.get_images_and_labels("Training_Images")
        recognizer.train(faces, np.array(ids))
        recognizer.save("Training_Image_Label/trainner.yml")
        messagebox.showinfo("Success", "Model Trained Successfully!")

    def get_images_and_labels(self, path):
        """Extract face samples and IDs from images in the given path."""
        detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".jpg")]

        face_samples = []
        ids = []

        for image_path in image_paths:
            pil_image = Image.open(image_path).convert('L')
            image_np = np.array(pil_image, 'uint8')

            try:
                # Assumes filename format: Name.ID.Sample.jpg
                id_ = int(os.path.split(image_path)[-1].split(".")[1])
            except (IndexError, ValueError):
                continue

            faces = detector.detectMultiScale(image_np)
            for (x, y, w, h) in faces:
                face_samples.append(image_np[y:y+h, x:x+w])
                ids.append(id_)

        return face_samples, ids

    def smart_attendance_window(self):
        self.smart_window = tk.Toplevel(self.window)
        self.smart_window.title("Smart Attendance")
        self.smart_window.geometry("600x400")

        tk.Label(self.smart_window, text="Enter Subject", font=('times', 14)).pack(pady=20)
        self.subject_entry = tk.Entry(self.smart_window, font=('times', 14))
        self.subject_entry.pack(pady=10)

        tk.Button(
            self.smart_window,
            text="Start Attendance",
            command=self.start_smart_attendance,
            font=('times', 14),
            bg="SkyBlue1"
        ).pack(pady=10)

    def start_smart_attendance(self):
        subject = self.subject_entry.get().strip()
        if not subject:
            messagebox.showerror("Error", "Please enter a subject.")
            return

        trainer_path = "Training_Image_Label/trainner.yml"
        cascade_path = "haarcascade_frontalface_default.xml"

        if not os.path.exists(trainer_path):
            messagebox.showerror("Error", "Trainer file not found. Please train the model first.")
            return

        if not os.path.exists(cascade_path):
            messagebox.showerror("Error", "Cascade file not found.")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(trainer_path)
        detector = cv2.CascadeClassifier(cascade_path)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot access the camera.")
            return
        self.is_camera_on = True
        attendance_marked = False
        THRESHOLD = 60
        TIMEOUT_SEC = 20
        start_time = time.time()

        while self.is_camera_on and (time.time() - start_time) < TIMEOUT_SEC:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read from camera.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

            for (x, y, w, h) in faces:
                id, confidence = recognizer.predict(gray[y:y + h, x:x + w])
                if confidence < THRESHOLD:
                    self.mark_attendance(id, subject)
                    messagebox.showinfo("Attendance", f"Attendance marked for ID: {id}.")
                    attendance_marked = True
                    self.is_camera_on = False
                    break

            cv2.imshow("Smart Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.is_camera_on = False

        if not attendance_marked:
            messagebox.showwarning("Timeout", "No recognized face detected within the time limit.")

    def train_recognizer(self):
        """Train LBPH recognizer using images from Training_Images folder."""
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces, ids = self.get_images_and_labels("Training_Images")
        if faces and ids:
            os.makedirs("Training_Image_Label", exist_ok=True)
            recognizer.train(faces, np.array(ids))
            recognizer.save("Training_Image_Label/trainner.yml")
            messagebox.showinfo("Success", "Model Trained Successfully!")
        else:
            messagebox.showwarning("Training", "No valid face data found.")


    def recognize_and_mark_attendance(self, subject):
        trainer_path = "Training_Image_Label/trainner.yml"
        cascade_path = "haarcascade_frontalface_default.xml"

        if not os.path.exists(trainer_path) or not os.path.exists(cascade_path):
            messagebox.showerror("Error", "Required files not found.")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(trainer_path)
        detector = cv2.CascadeClassifier(cascade_path)

        cap = cv2.VideoCapture(0)
        self.is_camera_on = True
        attendance_marked_for = None
        THRESHOLD = 60
        TIMEOUT_SEC = 20
        start_time = time.time()

        try:
            while self.is_camera_on and (time.time() - start_time) < TIMEOUT_SEC:
                ret, frame = cap.read()
                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = detector.detectMultiScale(gray, 1.1, 5)

                for (x, y, w, h) in faces:
                    label_id, distance = recognizer.predict(gray[y:y+h, x:x+w])
                    color = (0, 255, 0) if distance < THRESHOLD else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, f"ID:{label_id} dist:{distance:.1f}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                    if distance < THRESHOLD:
                        self.mark_attendance(student_id=label_id, subject=subject)
                        attendance_marked_for = label_id
                        self.is_camera_on = False
                        break

                cv2.imshow("Smart Attendance", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.is_camera_on = False

        if attendance_marked_for is not None:
            messagebox.showinfo("Attendance", f"Attendance marked for ID: {attendance_marked_for}.")
        else:
            messagebox.showwarning("Timeout", "No recognized face detected.")

    def mark_attendance(self, student_id, subject):
        folder = "SmartAttendance"
        os.makedirs(folder, exist_ok=True)
        date_str = datetime.now().strftime("%Y-%m")
        filename = os.path.join(folder, f"{subject}_{date_str}.csv")
        with open(filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([student_id, time.strftime("%Y-%m-%d %H:%M:%S")])

    def manual_attendance_window(self):
        manually_window = tk.Toplevel(self.window)
        manually_window.title("Manual Attendance")
        manually_window.geometry("600x400")
        tk.Label(manually_window, text="Enrollment number", font=('times', 14)).grid(row=0, column=0)
        enrollment_entry = tk.Entry(manually_window, font=('times', 14))
        enrollment_entry.grid(row=0, column=2)
        tk.Label(manually_window, text="Enter Name", font=('times', 14)).grid(row=1, column=0)
        name_entry = tk.Entry(manually_window, font=('times', 14))
        name_entry.grid(row=1, column=2)
        tk.Button(manually_window, text="Submit", font=('times', 14), bg="SkyBlue1", command=lambda: self.submit_manual_attendance(enrollment_entry, name_entry)).grid(row=3, column=2)

    def submit_manual_attendance(self, enrollment_entry, name_entry):
        enrollment = enrollment_entry.get().strip()
        name = name_entry.get().strip()
        if not enrollment or not name:
            messagebox.showerror("Error", "Both fields are required.")
            return
        folder = "ManualAttendance"
        if not os.path.exists(folder):
            os.makedirs(folder)
        with open(os.path.join(folder, "attendance.csv"), mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([enrollment, name, time.strftime("%Y-%m-%d %H:%M:%S")])
        messagebox.showinfo("Success", "Attendance marked successfully!")

    def admin_panel(self):
        self.admin_window = tk.Toplevel(self.window)
        self.admin_window.title("Admin Panel")
        self.admin_window.geometry("800x500")
        self.load_registered_students()

    def load_registered_students(self):
        try:
            student_data = pd.read_csv("./StudentDetails/StudentDetails.csv")
            for idx, student in student_data.iterrows():
                tk.Label(self.admin_window, text=f"ID: {student['Enrollment']} - Name: {student['Name']}", font=('times', 12)).pack(pady=5)
        except FileNotFoundError:
            messagebox.showerror("Error", "No registered students found.")
        self.admin_window.mainloop()

if __name__ == "__main__":
    root = tk.Tk()
    app = AttendanceSystem(root)
    root.protocol("WM_DELETE_WINDOW", app.stop_camera)
    root.mainloop()
