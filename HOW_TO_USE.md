# Athlete Face Recognition: how to use

## The first time only (about 10 minutes)
1. **Install Python.** Go to **python.org → Downloads**, download the installer for Windows and run it.
   Accept the default options. (If you already have Python, skip this step.)
2. Open the project folder and **double-click `Start Athlete App`** (the file named `Start Athlete App.pyw`).
   - If Windows asks how to open the file, choose **Python**.
   - If Windows shows a security warning, click **Open** / **Run**.
3. A small window appears and says **First-time setup**. Wait: it downloads and installs everything by
   itself (needs internet). Don't close it.
4. When the window says **The app is running**, the app opens in your web browser.
5. In the small window, click **Put a shortcut on my Desktop**.

## Every time after that
1. Double-click **Athlete Face Recognition** on your Desktop.
2. The app opens in your browser after a few seconds.
3. When you are done, click **Stop the app and close** in the small window.

The small window must stay open while you use the app (you can minimize it).

## Using the app
- **Recognize photos**: drop photos in, click *Recognize the uploaded photos*. Each photo is shown with names
  drawn on the faces, and you can download the results as a spreadsheet (CSV).
- **Add athletes**: upload a headshot for a new athlete, add more photos of someone, or turn a face the
  program could not name into a new athlete.
- **Results**: all processed photos. Filter by athlete, download the spreadsheets, or open the folder with the
  labeled photos.
- **Gallery**: who the program knows. You can remove an athlete here.

## Tips
- Use **clear, front-facing** photos with one person for headshots.
- After adding an athlete, click **Relabel all photos now** if you want older photos checked against them.
- If faces are being missed, in the left panel choose **High** for face detail, or **Some may be sideways**.
- Faces that are not recognized are labeled **Unknown**. This is normal for runners who are not in the gallery.
- Always look at the labeled photos for the first few batches to check that the names are right.

## If something goes wrong
- **The browser didn't open:** click **Open the app in the browser** in the small window.
- **The window shows a red message:** follow what it says. Usually closing the window and double-clicking
  the start file again fixes it.
- **"Python 3.11 is needed":** install Python from python.org (step 1 above), then try again.
- **Anything else:** send the file `logs/launcher.log` (in the project folder) to the person who maintains
  the project.

## Privacy
Everything runs on this computer. Only this computer can open the app; photos and the athlete gallery are
never sent anywhere (internet is only used for the first-time setup). The gallery contains facial data of the
athletes, so keep the project folder protected and make sure athletes have agreed to this use.
