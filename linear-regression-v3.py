import pandas as pd
import tensorflow as tf

data = pd.read_csv("/content/sample_data/california_housing_train.csv")
test_data = pd.read_csv("/content/sample_data/california_housing_test.csv")

x_raw = data[[
    "population",
    "households",
    "median_income"
]]
x_norm = (x_raw - x_raw.mean()) / x_raw.std()

# Convert to constant first, then use tf.cast to change the data type safely
x = tf.cast(tf.constant(x_norm.values), tf.float32)
y = tf.cast(tf.constant(tf.reshape(data['median_house_value'].values, (-1, 1))), tf.float32)

# Initialize weights and bias with float32
weights = tf.Variable(tf.zeros([3,1], dtype=tf.float32))
bias = tf.Variable(0.0, dtype=tf.float32)
learning_rate = 0.1

for epoch in range(1000):
  with tf.GradientTape() as tape:
    predictions = tf.add(tf.matmul(x, weights), bias)
    errors = y - predictions
    MSE = tf.reduce_mean(tf.square(errors))

  gradient = tape.gradient(MSE, [weights, bias])
  weights.assign_sub(learning_rate * gradient[0])
  bias.assign_sub(learning_rate * gradient[1])

  if epoch % 100 == 0:
    # Using f-strings to format the numpy outputs correctly
    print(f"MSE: {MSE.numpy():.2f}, weights: {weights.numpy().flatten()}, bias: {bias.numpy():.2f}")

# Testing
features = test_data[[
    "population",
    "households",
    "median_income"
]]

normailzed_features = (features - x_raw.mean()) / x_raw.std()

test_features = tf.cast(tf.convert_to_tensor(normailzed_features), dtype=tf.float32)
test_target = tf.cast(tf.reshape(test_data['median_house_value'].values, (-1, 1)), dtype=tf.float32)

test_predictions = tf.add(tf.matmul(test_features, weights), bias)

MAE = tf.reduce_mean(tf.abs(test_target - test_predictions))
print(MAE.numpy().flatten())



# print(weights.shape)
# print(x.shape)
# print(tf.matmul(x, weights))
print()
print(x.numpy().flatten())
print(y.numpy().flatten())
