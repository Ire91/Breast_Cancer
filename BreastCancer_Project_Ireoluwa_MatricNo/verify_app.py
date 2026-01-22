import requests
import time

url = 'http://127.0.0.1:5000/predict'
data = {
    'radius_mean': 14.0,
    'texture_mean': 20.5,
    'perimeter_mean': 90.0,
    'area_mean': 600.0,
    'smoothness_mean': 0.09
}

print("Waiting for app to start...")
time.sleep(5) 

try:
    response = requests.post(url, data=data)
    if response.status_code == 200:
        print("Success! Response received.")
        if "Prediction:" in response.text:
            print("Prediction found in response.")
            print(response.text[:200]) # First 200 chars
        else:
            print("Prediction NOT found in response.")
    else:
        print(f"Failed with status code: {response.status_code}")
except Exception as e:
    print(f"Error: {e}")
