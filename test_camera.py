import cv2
import sys

print("Testing camera access...")
print("-" * 50)

# Test 1: Try to open camera with CAP_DSHOW (Windows backend)
print("\n[Test 1] Opening camera with CAP_DSHOW (Windows)...")
try:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap.isOpened():
        print("✓ Camera opened successfully with CAP_DSHOW")
        ret, frame = cap.read()
        if ret:
            print(f"✓ Frame captured: {frame.shape}")
        else:
            print("✗ Failed to read frame from camera")
        cap.release()
    else:
        print("✗ Camera failed to open with CAP_DSHOW")
except Exception as e:
    print(f"✗ Error with CAP_DSHOW: {e}")

# Test 2: Try to open camera without backend specification
print("\n[Test 2] Opening camera with default backend...")
try:
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("✓ Camera opened successfully with default backend")
        ret, frame = cap.read()
        if ret:
            print(f"✓ Frame captured: {frame.shape}")
        else:
            print("✗ Failed to read frame from camera")
        cap.release()
    else:
        print("✗ Camera failed to open with default backend")
except Exception as e:
    print(f"✗ Error with default backend: {e}")

# Test 3: Try different camera indices
print("\n[Test 3] Scanning for available cameras (indices 0-5)...")
available_cameras = []
for i in range(6):
    try:
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                available_cameras.append(i)
                print(f"✓ Camera found at index {i}: {frame.shape}")
            cap.release()
    except:
        pass

if not available_cameras:
    print("✗ No cameras found")
else:
    print(f"\n✓ Found {len(available_cameras)} camera(s): indices {available_cameras}")

# Test 4: Check OpenCV version
print(f"\n[Test 4] OpenCV version: {cv2.__version__}")

print("\n" + "-" * 50)
print("Camera diagnostic complete.")
print("\nTroubleshooting tips:")
print("• Check if camera is physically connected")
print("• Restart your app after connecting camera")
print("• Close other apps using the camera (Teams, Zoom, etc.)")
print("• Check Device Manager for camera driver issues")
print("• Try running this script as Administrator")
