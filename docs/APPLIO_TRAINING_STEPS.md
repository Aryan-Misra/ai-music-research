# Building the AI Voice Model — Applio (RVC) on Google Colab

Goal: train an AI model of MY voice, then run my rough take through it (the Knob-2 "beautifier").
Dataset is ready: **voice_recordings_clean.wav** (30 min, mono, clean — meets Applio's 10–30 min
clean-audio requirement).

Official Applio Colab:
https://colab.research.google.com/github/iahispano/applio/blob/master/assets/Applio.ipynb

---

### Step 0 — Put the dataset in Google Drive
- Go to **drive.google.com**, sign in.
- Upload **voice_recordings_clean.wav** (drag it in, or New → File upload). Wait for it to finish
  (~a few minutes for 171 MB). Note where it lands (usually `MyDrive`).

### Step 1 — Open the Applio Colab (same Google account)
- Open the link above. You'll see a notebook = a list of cells, each with a ▶ play button.
- Run cells **top to bottom**. (If it warns "notebook not authored by Google" → **Run anyway**.)

### Step 2 — Install Applio
- Run the **Install Applio** cell. ~2 minutes. Wait for the green check before moving on.

### Step 3 — Connect Google Drive
- Run the **Mount Drive** cell and approve the popup (lets Colab read your uploaded file).
- Set the dataset path to your file, e.g. `/content/drive/MyDrive/voice_recordings_clean.wav`.

### Step 4 — Name the model
- **Model Name:** something simple, no spaces (e.g. `myvoice`).
- Make sure **RVC Version = V2**.

### Step 5 — Preprocess
- Run **Preprocess Dataset**. Done when it says **"preprocessed successfully."**

### Step 6 — Extract features
- Run **Extract Features**. Done when it says **"extracted successfully."**

### Step 7 — Train (the long part)
- Run **Start Training**. This takes roughly **30–60 minutes**.
- Keep the tab open and active (Colab disconnects idle sessions). Watch the epoch logs / TensorBoard.
- Colab free runtime is ~4 hours, so training fits.

### Step 8 — Use it (inference / the actual beautifying)
- After training, go to the **Inference** section.
- Upload my rough take (e.g. **tuning test.wav**), select my trained model, and convert.
- The output = my take re-sung in my own clean voice = the no-roboticness "beautifier" result.

---

**Honest notes / gotchas**
- Keep the browser tab active during training or Colab may disconnect.
- If preprocessing complains about the file, double-check the Drive path is exactly right.
- First training run, ~300–500 epochs is a reasonable target; more isn't always better (can overfit).
- This produces the **AI voice-model version of Knob 2** that replaces the DSP baseline in the pipeline.
