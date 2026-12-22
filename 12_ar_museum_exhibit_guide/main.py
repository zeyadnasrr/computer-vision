import cv2
import numpy as np


def run_ar_guide(camera_index: int = 0) -> None:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    cap = cv2.VideoCapture(camera_index)
    labels = {0: "MSA Engineering Exhibit", 1: "Historical Artifact A"}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        corners, ids, _ = detector.detectMarkers(frame)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for c, m_id in zip(corners, ids.flatten()):
                pt = tuple(c[0][0].astype(int))
                text = labels.get(int(m_id), f"Marker {m_id}")
                cv2.putText(frame, text, (pt[0], pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("AR Guide", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_ar_guide()
