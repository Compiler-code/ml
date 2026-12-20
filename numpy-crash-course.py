# Numpy Crash Course
import numpy as np

def examine(data):
  return {
      "shape": data.shape,
      "dimensions": data.ndim,
      "average_brightness": str(np.mean(data)),
      "minimum_brightness": str(np.min(data)),
      "maximum_brightness": str(np.max(data))
  }

def modify(function: str, mod, data):
  if function == "incriment": modded_data = data + mod
  elif function == "decirment": modded_data = data - mod
  else: print("Invalid function")

  return np.clip(modded_data, 0, 255)


def compare(data1, data2):
  a = np.mean(data1)
  b = np.mean(data2)
  cmp = None

  if a > b: cmp = a - b
  elif a < b: cmp = b - a
  else: cmp = 0

  return f"Dataset 1 has an average brightness of {a}, Dataset 2 has an average brightness of {b}, the differene is {cmp}"


def random_image(data):
  return modify("incriment", np.random.randint(0, 255), data)


image = np.array([45, 80, 100, 120, 60, 90, 130, 150, 70, 110, 160, 190, 30, 65, 100, 140])
image_data = image.reshape(4,4)

image2 = modify("incriment", 10, image)
image2_data = image2.reshape(4,4)

image3 = modify("decirment", 10, image)
image3_data = image3.reshape(4,4)

image4 = random_image(image)
image4_data = image4.reshape(4,4)



if __name__ == "__main__":
  print("Image 1: " + int(examine(image_data)))
  print("Image 2: " + int(examine(image2_data)))
  print("Image 3: " + int(examine(image3_data)))
  print("Image 4: " + int(examine(image4_data)))

  print("\nComparisons\n")

  print(compare(image_data, image2_data))
  print(compare(image2_data, image3_data))
  print(compare(image3_data, image4_data))
