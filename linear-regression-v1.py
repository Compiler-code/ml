# Simple Linear Regression Model 1
import tensorflow as tf

x  = tf.constant([1, 2, 3, 4, 5], dtype=tf.float32)
y = tf.constant([50, 90, 130, 170, 210], dtype=tf.float32)

weight = tf.Variable(10.0)
bias = tf.Variable(5.0)
learning_rate = 0.001

for epoch in range(10000):
  with tf.GradientTape() as tape:
    predictions = weight*x + bias
    errors = y - predictions
    MSE = tf.reduce_mean(tf.square(errors))

  gradients = tape.gradient(MSE, [weight, bias])
  weight.assign_sub(learning_rate * gradients[0])
  bias.assign_sub(learning_rate * gradients[1])

  if epoch % 10 == 0: print(f"Epoch {epoch}: MSE = {MSE.numpy()}")

print("Weight:", weight.numpy())
print("Bias:", bias.numpy())
