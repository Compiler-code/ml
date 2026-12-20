# Simple Linear Regression Model 2
import tensorflow as tf

x = tf.constant([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0], dtype=tf.float32)
y = tf.constant([52.0, 56.0, 61.0, 64.0, 68.0, 70.0, 75.0, 77.0, 82.0, 88.0, 93.0, 97.0], dtype=tf.float32)

weight = tf.Variable(0.0)
bias = tf.Variable(0.0)
learning_rate = 0.01

for session in range(100000):
  with tf.GradientTape() as tape:
    predictions = weight*x + bias
    mse = tf.reduce_mean(tf.square(y - predictions))

  gradient = tape.gradient(mse, [weight, bias])
  weight.assign_sub(learning_rate * gradient[0])
  bias.assign_sub(learning_rate * gradient[1])
  if session % 25000 == 0: print(f"MSE: {mse}, Weight: {weight}, Bias: {bias}")

inp = tf.convert_to_tensor(float( input("Input the amount of hours studies: ")))
print(f"You most likely scored: {tf.round(inp*weight + bias)}")
