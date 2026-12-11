"""
voice_alert.py
Simple text-to-speech alert system using pyttsx3 with a cooldown timer.
"""

import threading
import time
import pyttsx3

try:
    import pythoncom
except ImportError:
    pythoncom = None

ALERT_MESSAGE = "Please remove your mask to mark your attendance."


class VoiceAlert:
    def __init__(self, cooldown_seconds=6):
        self.cooldown_seconds = cooldown_seconds
        self.last_spoken_time = 0
        self.is_speaking = False

    def _speak_in_background(self, text):
        """Run pyttsx3 inside a background thread so the Streamlit UI does not freeze."""
        try:
            # Windows COM initialization is needed when pyttsx3 runs in a separate thread
            if pythoncom is not None:
                pythoncom.CoInitialize()

            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print("Voice alert error:", e)
        finally:
            self.is_speaking = False
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def speak(self, text=ALERT_MESSAGE):
        """Speak the alert message only if the cooldown time has passed."""
        current_time = time.time()

        # Skip if already speaking or still inside cooldown window
        if self.is_speaking:
            return False
        if (current_time - self.last_spoken_time) < self.cooldown_seconds:
            return False

        self.last_spoken_time = current_time
        self.is_speaking = True

        thread = threading.Thread(
            target=self._speak_in_background,
            args=(text,),
            daemon=True,
        )
        thread.start()
        return True
