Define network via macro:
define_neural_network!(NeuralNetwork, input_size: 2, layers: [dense(2, sigmoid), dense(1, sigmoid)], learning_rate: 0.1);
Extend and train:
let mut nn = NeuralNetworkExtension::new(2, &vec![2, 1]);
nn.train(&inputs, &targets, 10000, 0.1);
let output = nn.compute_output(&input);
Features

Macro: Generates weights, forward/train methods; supports dense/conv2d.
Extensions: Residuals (size-matched), borrow safety.
ML: Forward pass with sigmoid/residuals; vanilla gradient descent.

Limitations

Simplified backprop; no GPU/advanced optimizers.
Residuals skipped on size mismatch.
