use neural_macro::define_neural_network;
use rand::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;

define_neural_network!(NeuralNetwork, input_size: 2, layers: [dense(2, sigmoid), dense(1, sigmoid)], learning_rate: 0.1);

#[derive(Clone)]
struct LayerExtension {
    neurons: Vec<Neuron>, // Added for full layer management in extension
    activation: Rc<RefCell<Vec<f32>>>,
    output: Rc<RefCell<Vec<f32>>>,
    previous_output: Option<Rc<RefCell<Vec<f32>>>>,
}

#[derive(Clone)]
struct Neuron {
    weights: Vec<f32>,
    bias: f32,
}

impl Neuron {
    fn new(input_size: usize) -> Self {
        let mut rng = rand::thread_rng();
        Neuron {
            weights: (0..input_size).map(|_| rng.gen_range(-1.0..1.0)).collect(),
            bias: rng.gen_range(-1.0..1.0),
        }
    }
}

struct NeuralNetworkExtension {
    base: NeuralNetwork,
    layers: Vec<LayerExtension>,
    input_size: usize,
}

impl NeuralNetworkExtension {
    fn new(input_size: usize, layer_sizes: &[usize]) -> Self {
        let base = NeuralNetwork::new();
        let mut layers = Vec::with_capacity(layer_sizes.len());
        let mut prev_out: Option<Rc<RefCell<Vec<f32>>>> = None;
        let mut prev_size = input_size;

        for &size in layer_sizes.iter() {
            let neurons: Vec<Neuron> = (0..size).map(|_| Neuron::new(prev_size)).collect();
            let activation = Rc::new(RefCell::new(vec![0.0; size]));
            let output = Rc::new(RefCell::new(vec![0.0; size]));
            let previous_output = prev_out.as_ref().and_then(|po| {
                if prev_size == size {
                    Some(po.clone())
                } else {
                    None
                }
            });
            layers.push(LayerExtension {
                neurons,
                activation,
                output: output.clone(),
                previous_output,
            });
            prev_out = Some(output);
            prev_size = size;
        }

        NeuralNetworkExtension {
            base,
            layers,
            input_size,
        }
    }

    // Прямой проход (compute_output): Вычисляет взвешенные суммы, применяет функцию активации (сигмоиду) и добавляет остаточные связи, если доступен выход предыдущего слоя.
    // Borrow Checker в действии: Немутабельные ссылки - используем &self (immutable), но мутируем output через borrow_mut() из RefCell, обходя compile-time borrow checker (проверка на runtime).
    fn compute_output(&self, input: &[f32]) -> Vec<f32> {
        if self.layers.is_empty() {
            return input.to_vec();
        }

        // Handle first layer
        {
            let layer = &self.layers[0];
            let mut act_mut = layer.activation.borrow_mut();
            let mut out_mut = layer.output.borrow_mut();
            for (i, neuron) in layer.neurons.iter().enumerate() {
                let mut sum = neuron.bias;
                for (j, &w) in neuron.weights.iter().enumerate() {
                    sum += w * input.get(j).copied().unwrap_or(0.0);
                }
                act_mut[i] = sigmoid(sum);
            }
            out_mut.clone_from(&act_mut);
            if let Some(prev) = &layer.previous_output {
                let prev_b = prev.borrow();
                for k in 0..out_mut.len().min(prev_b.len()) {
                    out_mut[k] += prev_b[k];
                }
            }
        }

        // Handle subsequent layers
        for i in 1..self.layers.len() {
            let layer = &self.layers[i];
            let prev_out_ref = self.layers[i - 1].output.borrow();
            let input_for_layer: &[f32] = &prev_out_ref;

            let mut act_mut = layer.activation.borrow_mut();
            let mut out_mut = layer.output.borrow_mut();
            for (neur_idx, neuron) in layer.neurons.iter().enumerate() {
                let mut sum = neuron.bias;
                for (j, &w) in neuron.weights.iter().enumerate() {
                    sum += w * input_for_layer.get(j).copied().unwrap_or(0.0);
                }
                act_mut[neur_idx] = sigmoid(sum);
            }
            out_mut.clone_from(&act_mut);

            if let Some(prev) = &layer.previous_output {
                let prev_b = prev.borrow();
                for k in 0..out_mut.len().min(prev_b.len()) {
                    out_mut[k] += prev_b[k];
                }
            }
        }

        self.layers.last().unwrap().output.borrow().clone()
    }

    // Обучение (train): Использует простейший градиентный спуск для обновления весов на основе ошибки между выходом и целевым значением.
    // Borrow Checker в действии: Мутабельные ссылки - &mut self для эксклюзивного доступа к обновлению весов и смещений.
    fn train(
        &mut self,
        inputs: &[Vec<f32>],
        targets: &[Vec<f32>],
        epochs: usize,
        learning_rate: f32,
    ) {
        for _ in 0..epochs {
            for (input_idx, input) in inputs.iter().enumerate() {
                let target = &targets[input_idx];
                let _ = self.compute_output(input); // Forward pass to set activations/outputs

                let num_layers = self.layers.len();
                if num_layers == 0 {
                    continue;
                }

                let last_idx = num_layers - 1;
                let output_size = self.layers[last_idx].neurons.len();

                let mut current_delta_out: Vec<f32> = {
                    let last_out = self.layers[last_idx].output.borrow();
                    (0..output_size)
                        .map(|i| {
                            last_out.get(i).copied().unwrap_or(0.0)
                                - target.get(i).copied().unwrap_or(0.0)
                        })
                        .collect()
                };

                for l in (0..num_layers).rev() {
                    let is_residual = self.layers[l].previous_output.is_some();

                    let delta_z: Vec<f32> = {
                        let act = self.layers[l].activation.borrow();
                        (0..act.len())
                            .map(|i| current_delta_out[i] * act[i] * (1.0 - act[i]))
                            .collect()
                    };

                    // Get the input values first, then drop the borrow before mutating neurons
                    let layer_input_values: Vec<f32> = if l == 0 {
                        input.to_vec()
                    } else {
                        self.layers[l - 1].output.borrow().clone()
                    };

                    for (i, neuron) in self.layers[l].neurons.iter_mut().enumerate() {
                        neuron.bias -= learning_rate * delta_z[i];
                        for j in 0..neuron.weights.len() {
                            neuron.weights[j] -= learning_rate
                                * delta_z[i]
                                * layer_input_values.get(j).copied().unwrap_or(0.0);
                        }
                    }

                    if l > 0 {
                        let prev_size = self.layers[l - 1].neurons.len();
                        let mut new_delta_out = vec![0.0; prev_size];
                        for j in 0..prev_size {
                            let mut sum = 0.0;
                            for i in 0..self.layers[l].neurons.len() {
                                sum += delta_z[i] * self.layers[l].neurons[i].weights[j];
                            }
                            new_delta_out[j] = sum;
                            if is_residual {
                                new_delta_out[j] += current_delta_out[j];
                            }
                        }
                        current_delta_out = new_delta_out;
                    }
                }

                self.base.train(input, target); // Integrate macro's basic train for weights sync
            }
        }
    }

    // Borrow Checker в действии: Lifetimes - возвращается ссылка 'a на веса, связанная с временем жизни &self. Мутация сети при активной ссылке вызовет compile-time ошибку borrow checker.
    fn get_neuron_weights<'a>(&'a self, layer_idx: usize, neuron_idx: usize) -> &'a Vec<f32> {
        &self.layers[layer_idx].neurons[neuron_idx].weights
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn main() {
    let input_size = 2;
    let layer_sizes = vec![2, 1];
    let mut nn = NeuralNetworkExtension::new(input_size, &layer_sizes);

    let inputs = vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
    ];
    let targets = vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]];

    nn.train(&inputs, &targets, 10000, 0.1);

    for input in inputs.iter() {
        let output = nn.compute_output(input);
        println!("Input: {:?}, Output: {:?}", input, output);
    }

    let weights_ref = nn.get_neuron_weights(0, 0);
    println!("Weights: {:?}", weights_ref);
    // nn.train(...) here would fail compilation due to lifetime borrow checker enforcement
}
