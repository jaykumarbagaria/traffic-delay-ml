import xml.etree.ElementTree as ET
import pandas as pd

# Load XML file
tree = ET.parse("data/tripinfo.xml")
root = tree.getroot()

data = []

# Extract vehicle statistics
for trip in root.findall("tripinfo"):
    
    duration = float(trip.get("duration"))
    waiting = float(trip.get("waitingTime"))
    delay = float(trip.get("timeLoss"))

    data.append([duration, waiting, delay])

# Create dataframe
df = pd.DataFrame(data, columns=["duration", "waiting_time", "delay"])

# Save dataset
df.to_csv("data/traffic_dataset.csv", index=False)

print("Dataset created successfully")
print(df.head())
