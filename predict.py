from PIL import Image
import torch

img = Image.open("test.jpg")
img = val_transform(img).unsqueeze(0)

model.load_state_dict(torch.load("models/model.pth"))
model.eval()

output = model(img)
pred = torch.argmax(output)

print(pred)