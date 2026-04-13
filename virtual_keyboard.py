import cv2
import mediapipe as mp
import time
import math
import pyautogui

class HandTracker:
    def __init__(self, max_hands=1, detection_con=0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=max_hands, min_detection_confidence=detection_con)
        self.mp_draw = mp.solutions.drawing_utils

    def find_hands(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        return results

    def get_pointer_positions(self, hand_landmarks, w, h):
        # İşaret parmağı ucu (8) ve Başparmak ucu (4)
        index_finger = hand_landmarks.landmark[8]
        thumb = hand_landmarks.landmark[4]
        return (int(index_finger.x * w), int(index_finger.y * h)), \
               (int(thumb.x * w), int(thumb.y * h))

class VirtualKeyboard:
    def __init__(self):
        self.keys = [
            ["Q","W","E","R","T","Y","U","I","O","P"],
            ["A","S","D","F","G","H","J","K","L","ENTER"],
            ["Z","X","C","V","B","N","M","BACK","SHIFT"],
            ["CAPS","SPACE"]
        ]
        self.shift_on = False
        self.caps_on = False
        self.last_press_time = 0
        self.press_delay = 0.6  # Tıklama hızı

    def draw(self, frame, pointer_pos):
        h, w, _ = frame.shape
        max_keys = 10
        key_w = w // (max_keys + 2)
        key_h = key_w
        start_x = (w - key_w * max_keys) // 2
        start_y = int(h * 0.45)

        clicked_key = None

        for i, row in enumerate(self.keys):
            for j, key in enumerate(row):
                # Tuş boyutlandırma mantığı
                if key == "SPACE":
                    x, y, width = start_x + key_w, start_y + i * key_h, key_w * 4
                elif key == "CAPS":
                    x, y, width = start_x, start_y + i * key_h, key_w
                else:
                    x, y, width = start_x + j * key_w, start_y + i * key_h, key_w

                # Hover (Üzerine gelme) efekti
                is_hover = x < pointer_pos[0] < x + width and y < pointer_pos[1] < y + key_h
                color = (200, 200, 200) if is_hover else (255, 0, 255)
                
                # Özel tuş renkleri
                if (key == "SHIFT" and self.shift_on) or (key == "CAPS" and self.caps_on):
                    color = (0, 255, 0)

                cv2.rectangle(frame, (x, y), (x + width, y + key_h), color, -1 if is_hover else 2)
                text_color = (0, 0, 0) if is_hover else (255, 255, 255)
                cv2.putText(frame, key, (x + 5, y + int(key_h * 0.7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)

                if is_hover:
                    clicked_key = key

        return frame, clicked_key

def main():
    cap = cv2.VideoCapture(0)
    tracker = HandTracker()
    keyboard = VirtualKeyboard()
    final_text = ""

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        results = tracker.find_hands(frame)
        
        pointer_pos = (0, 0)
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                index_pos, thumb_pos = tracker.get_pointer_positions(hand_lms, w, h)
                pointer_pos = index_pos
                tracker.mp_draw.draw_landmarks(frame, hand_lms, tracker.mp_hands.HAND_CONNECTIONS)
                
                # Tıklama kontrolü (İşaret ve başparmak arası mesafe)
                dist = math.hypot(index_pos[0] - thumb_pos[0], index_pos[1] - thumb_pos[1])
                cv2.circle(frame, index_pos, 10, (0, 255, 0), cv2.FILLED)

                # Klavye etkileşimi
                frame, current_key = keyboard.draw(frame, pointer_pos)
                
                if current_key and dist < 30:
                    current_time = time.time()
                    if current_time - keyboard.last_press_time > keyboard.press_delay:
                        # İşletim sistemine tuş gönder
                        if current_key == "SPACE": 
                            pyautogui.press("space")
                            final_text += " "
                        elif current_key == "BACK": 
                            pyautogui.press("backspace")
                            final_text = final_text[:-1]
                        elif current_key == "ENTER": 
                            pyautogui.press("enter")
                            final_text += "\n"
                        elif current_key == "SHIFT": 
                            keyboard.shift_on = True
                        elif current_key == "CAPS": 
                            keyboard.caps_on = not keyboard.caps_on
                        else:
                            char = current_key.upper() if (keyboard.shift_on or keyboard.caps_on) else current_key.lower()
                            pyautogui.write(char)
                            final_text += char
                            keyboard.shift_on = False
                        
                        keyboard.last_press_time = current_time
        else:
            frame, _ = keyboard.draw(frame, pointer_pos)

        # Görsel Metin Kutusu
        cv2.rectangle(frame, (20, 20), (w - 20, 80), (50, 50, 50), -1)
        cv2.putText(frame, final_text[-30:], (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Senior Virtual Keyboard", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
