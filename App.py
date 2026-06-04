from flask import Flask, render_template, flash, request, session, send_file
import sys
import dlib
import cv2
import time
from matplotlib import pyplot as plt
from tkinter import messagebox
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

import numpy as np

app = Flask(__name__)
app.config.from_object(__name__)
app.config['SECRET_KEY'] = '7d441f27d441f27567d441f2b6176a'


@app.route("/")
def homepage():
    return render_template('index.html')


@app.route('/Predict')
def Predict():
    return render_template('Predict.html')


from tkinter import *
import os
from tkinter import filedialog


@app.route('/Predict1')
def Predict1():
    return render_template('Predict1.html')


@app.route('/res', methods=['POST'])
def res():
    button_clicked = request.form.get('submit')  # 'submit' is the name of the button
    if button_clicked == 'submit':
        return render_template('Predict.html')


@app.route('/predict', methods=['POST'])
def predict():
    button_clicked = request.form.get('submit')  # 'submit' is the name of the button
    if button_clicked == 'Image':

        file = request.files['file']
        import random
        fnew = random.randint(111, 999)
        savename = str(fnew) + file.filename
        file.save("static/upload/" + savename)

        import_file_path = "static/upload/" + savename

        model = load_model('Mail/Model/deepfake-detection-model.h5')

        # cap = cv2.VideoCapture(import_file_path)
        # frameRate = cap.get(5)
        crop_img = cv2.imread(import_file_path)
        data = img_to_array(cv2.resize(crop_img, (128, 128))).flatten() / 255.0
        data = data.reshape(-1, 128, 128, 3)
        # print(model.predict_classes(data))
        result = model.predict(data)
        ind = np.argmax(result)
        confidence = np.max(result) * 100  # get confidence in %
        out = ''

        if ind == 0:

            out = "Fake"

        elif ind == 1:

            out = "Real"

        print(out)

        score = f"{confidence:.2f}%"

        cv2.putText(crop_img, out, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        # cv2.imshow("cropped", cropped)
        cv2.imshow("Output", crop_img)
        # cv2.waitKey(0)
        # cv2.waitKey(0)
        cv2.imwrite("static/Out/alert.jpg", crop_img)

        # Create matplotlib chart
        labels = ['Fake', 'Real']
        scores = [result[0][0] * 100, result[0][1] * 100]

        plt.figure(figsize=(6, 4))
        plt.bar(labels, scores, color=['red', 'green'])
        plt.ylim(0, 100)
        plt.ylabel('Confidence (%)')
        plt.title('Prediction Confidence')

        # Save chart
        chart_filename = 'chart.png'
        chart_path = os.path.join('static', 'Out', chart_filename)
        plt.savefig(chart_path)
        plt.close()

        chart_image = 'static/Out/chart.png'

        return render_template('Result.html', org=import_file_path, score=score,out=out, chart_image=chart_image)




    else:
        # No button was clicked (shouldn't happen in this case)
        return "No button was clicked"
import random
model = load_model('Mail/Model/deepfake-detection-model.h5')


@app.route('/predict1', methods=['POST'])
def predict1():
    button_clicked = request.form.get('submit')  # 'submit' is the name of the button
    if button_clicked == 'Video':
        prediction_summary = None
        fake_count = 0
        real_count = 0
        total_faces = 0
        chart_image = None
        output_image = None

        if request.method == 'POST':
            file = request.files['file1']

            fnew = random.randint(111, 999)
            savename = str(fnew) + file.filename
            upload_path = os.path.join('static', 'upload', savename)
            file.save(upload_path)

            import_file_path = upload_path
            input_shape = (128, 128, 3)

            # Face detector
            detector = dlib.get_frontal_face_detector()

            # Video capture
            cap = cv2.VideoCapture(import_file_path)
            frameRate = cap.get(cv2.CAP_PROP_FPS)

            while cap.isOpened():
                frameId = cap.get(cv2.CAP_PROP_POS_FRAMES)
                ret, frame = cap.read()
                if not ret:
                    break

                if frameId % round(frameRate) == 0:  # Process 1 frame per second
                    face_rects, scores, idx = detector.run(frame, 0)
                    for i, d in enumerate(face_rects):
                        h, w = frame.shape[:2]
                        x1 = max(0, d.left())
                        y1 = max(0, d.top())
                        x2 = min(w, d.right())
                        y2 = min(h, d.bottom())

                        # Crop face and preprocess
                        crop_img = frame[y1:y2, x1:x2]
                        if crop_img.size == 0:
                            continue  # Skip if crop invalid

                        data = img_to_array(cv2.resize(crop_img, input_shape[:2])) / 255.0
                        data = data.reshape(-1, 128, 128, 3)

                        # Prediction
                        result = model.predict(data)
                        ind = np.argmax(result)
                        out = "Fake" if ind == 0 else "Real"
                        print(out)

                        # Count
                        total_faces += 1
                        if out == "Fake":
                            fake_count += 1
                        else:
                            real_count += 1

                        # Draw on frame
                        color = (0, 0, 255) if out == "Fake" else (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, out, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # Save the latest processed frame
                output_filename = 'alert.jpg'
                output_path = os.path.join('static', 'Out', output_filename)
                cv2.imwrite(output_path, frame)
                output_image = output_filename

                # Optional: stop after certain frames if video is long
                # if frameId > frameRate * 30:  # Stop after 30 seconds
                #     break

            # Cleanup
            cap.release()
            cv2.destroyAllWindows()

            # After full video processing
            if total_faces > 0:
                fake_percent = (fake_count / total_faces) * 100
                real_percent = (real_count / total_faces) * 100
                prediction_summary = f"Fake: {fake_percent:.2f}% | Real: {real_percent:.2f}%"
            else:
                prediction_summary = "No faces detected."

            # Create matplotlib chart
            labels = ['Fake', 'Real']
            values = [fake_count, real_count]

            plt.figure(figsize=(6, 4))
            plt.bar(labels, values, color=['red', 'green'])
            plt.title('Overall Prediction Result')
            plt.ylabel('Face Count')
            plt.ylim(0, max(values) + 1)

            chart_filename = 'chart.png'
            chart_path = os.path.join('static', 'Out', chart_filename)
            plt.savefig(chart_path)
            plt.close()

            chart_image = chart_filename

        return render_template('VideoResult.html', prediction_summary=prediction_summary, chart_image=chart_image,
                               output_image=output_image)



def sendmsg(targetno, message):
    import requests
    requests.post(
        "http://sms.creativepoint.in/api/push.json?apikey=6555c521622c1&route=transsms&sender=FSSMSS&mobileno=" + targetno + "&text=Dear customer your msg is " + message + "  Sent By FSMSG FSSMSS")


def sendmail(Mailid, message):
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    from email.mime.base import MIMEBase
    from email import encoders

    fromaddr = "projectmailm@gmail.com"
    toaddr = Mailid

    # instance of MIMEMultipart
    msg = MIMEMultipart()

    # storing the senders email address
    msg['From'] = fromaddr

    # storing the receivers email address
    msg['To'] = toaddr

    # storing the subject
    msg['Subject'] = "Alert"

    # string to store the body of the mail
    body = message

    # attach the body with the msg instance
    msg.attach(MIMEText(body, 'plain'))

    # creates SMTP session
    s = smtplib.SMTP('smtp.gmail.com', 587)

    # start TLS for security
    s.starttls()

    # Authentication
    s.login(fromaddr, "qmgn xecl bkqv musr")

    # Converts the Multipart msg into a string
    text = msg.as_string()

    # sending the mail
    s.sendmail(fromaddr, toaddr, text)

    # terminating the session
    s.quit()


if __name__ == '__main__':
    # app.run(host='0.0.0.0',debug = True, port = 5000)
    app.run(debug=True, use_reloader=True)
