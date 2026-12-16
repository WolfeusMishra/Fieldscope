# Fieldscope

Fieldscope is a browser based object detection and tracking demo. It connects to a webcam, detects common objects, draws labeled boxes, and assigns short lived tracking IDs across nearby frames.

## Run locally

Camera access requires HTTPS or localhost. With Python installed, run:

```bash
python3 -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000), choose **Connect camera**, and allow camera access. Press **Start tracking** after the camera preview appears.

The app loads TensorFlow.js and COCO-SSD from jsDelivr when opened, so an internet connection is needed the first time. Inference runs in the browser. Camera video is not uploaded or recorded.

## What it includes

- Camera selection and reconnect controls
- Live object detection with confidence labels
- Consistent IDs for objects across nearby frames
- Sensitivity and object category controls
- Live counts, detected types, and approximate processing rate
- Responsive interface for desktop and mobile screens

## Notes

Detection uses the COCO-SSD Lite MobileNet model. It recognizes common COCO object classes. Tracking IDs use frame to frame position matching, so an ID can change when objects cross, disappear, or move rapidly. IDs are only meaningful within one session.

For a deployed version, host the static files on an HTTPS enabled site. The browser will ask the user to grant camera access.
