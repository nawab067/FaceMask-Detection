"""
voice_alert.py
Plays a voice message using pyttsx3 without freezing the camera screen.
"""

import threading
import time
import pyttsx3
import pythoncom

ALERT_MESSAGE = "Please remove your mask to mark your attendance."


class VoiceAlert:
    cooldown_seconds = 6
    last_spoken_time = 0
    is_speaking = False

    @staticmethod
    def _play_voice(text):
        # Speak in a background thread so the video feed stays smooth
        try:
            pythoncom.CoInitialize()  # Required on Windows for pyttsx3 in threads
            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as error:
            print("Voice alert skipped:", error)
        finally:
            VoiceAlert.is_speaking = False
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    @staticmethod
    def speak(text=ALERT_MESSAGE):
        # Wait for the cooldown time before repeating the alert
        now = time.time()
        if VoiceAlert.is_speaking:
            return False
        if (now - VoiceAlert.last_spoken_time) < VoiceAlert.cooldown_seconds:
            return False

        VoiceAlert.last_spoken_time = now
        VoiceAlert.is_speaking = True

        worker = threading.Thread(target=VoiceAlert._play_voice, args=(text,), daemon=True)
        worker.start()
        return True
