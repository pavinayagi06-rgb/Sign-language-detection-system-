import cv2
import os
import time

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'dataset')
    
    # Target folders to capture data for
    targets = ["ONE", "TWO", "THREE", "FOUR", "FIVE"]
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    print("===============================")
    print("DATASET CAPTURE UTILITY")
    print("===============================")
    print("Instructions:")
    print("- Press 'N' to go to the NEXT number.")
    print("- Press 'S' to SAVE a snapshot to the current folder.")
    print("- Press 'Q' to QUIT.")
    print("Make sure you capture a variety of slightly different angles/finger flexions! (10-15 per number recommended)")
    
    current_idx = 0
    
    while True:
        target_folder = targets[current_idx]
        save_dir = os.path.join(dataset_dir, target_folder)
        os.makedirs(save_dir, exist_ok=True)
        
        target_count = len(os.listdir(save_dir))
        
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        display_frame = frame.copy()
        
        cv2.putText(display_frame, f"Capturing for: {target_folder}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Saved count: {target_count}", (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2)
        cv2.putText(display_frame, "Press 'S' to save, 'N' for next digit, 'Q' to quit", (20, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Capture Dataset", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            current_idx = (current_idx + 1) % len(targets)
        elif key == ord('s'):
            filename = os.path.join(save_dir, f"{target_folder}_{int(time.time()*1000)}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved: {filename}")
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
