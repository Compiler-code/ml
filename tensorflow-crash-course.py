# Tensorflow Crash Course
import tensorflow as tf

data = tf.constant([
  [45, 80, 100, 120],
  [60, 90, 130, 150],
  [70, 110, 160, 190],
  [30, 65, 100, 140]
], dtype=tf.float32)

print(data.shape)
print(tf.rank(data))
print(tf.reduce_mean(data))
print(tf.reduce_min(data))
print(tf.reduce_max(data))

normalized_data = data / 255

if __name__ == "__main__":
  print(normalized_data)
