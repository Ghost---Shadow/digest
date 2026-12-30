# Net2Net: Accelerating Learning via Knowledge Transfer

## Meta

* **Name**: [NET2NET: ACCELERATING LEARNING VIA KNOWLEDGE TRANSFER](https://arxiv.org/abs/1511.05641)
* **Journal**: ICLR
* **Year**: 2016
* **Authors**: 
  1. Google Inc.
  2. University of Washington
* **Code**: None linked in the paper
* **One-liner**: Start a wider or deeper network with the same function as a trained smaller one, by copying units or inserting identity layers, then keep training.
* **Model**: Inception-BN
* **Datasets**: ImageNet
* **Baselines**: Random padding of the widened matrices; training from random initialization

## Formulas

### Weight Matrix

![Which weights the model uses](weight_matrix.png)

- **Used:** Every weight of the student. Widening turns a layer's inputs-by-units matrix into a larger one; deepening adds a units-by-units matrix.
- **Unused:** Nothing sits out or is thrown away. Widening copies columns of one layer, copies the matching rows of the next and divides them by the number of copies. Deepening adds an identity matrix, ones on the diagonal and zeros elsewhere.
- **Training:** The teacher is trained first. All student weights then train, none frozen. Without dropout or similar randomness, small noise is added to every copy but the first.

### Function Preservation

```math
\forall x, \quad f(x; \theta) = g(x; \theta')
```

where:
- $f(x; \theta)$: Teacher network. $g(x; \theta')$: Student network at initialization, wider or deeper.

### Net2WiderNet

```math
U^{(i)}_{k,j} = \frac{1}{\vert \lbrace x : g^{(i-1)}(x) = g^{(i-1)}(k) \rbrace \vert} \thinspace W^{(i)}_{g^{(i-1)}(k), \thinspace g^{(i)}(j)}
```

where:
- $W^{(i)}, U^{(i)}$: Teacher and student weights of layer $i$, rows indexing inputs and columns indexing units.
- $g^{(i)}(j)$: Teacher unit that student unit $j$ copies: $j$ itself if the teacher has it, else one sampled at random with replacement. Input and output units are not remapped.
- The fraction splits an outgoing weight among the copies of the unit it comes from.
- Convolutions map channels instead of units. Batch norm parameters and concatenations must follow the same mapping.

### Net2DeeperNet

```math
h^{(i)} = \phi \left( h^{(i-1) \top} W^{(i)} \right) \quad \rightarrow \quad h^{(i)} = \phi \left( U^{(i) \top} \phi \left( W^{(i) \top} h^{(i-1)} \right) \right), \qquad U^{(i)} = I
```

where:
- $\phi$: Activation, which must satisfy $\phi(I \phi(v)) = \phi(v)$; ReLU does, the logistic sigmoid does not.
- Convolutions use identity filters. With batch norm, the output scale and bias are set to undo the normalization.

### Cost

- **Compute**: The transformation copies weights. Identity layers with batch norm also need forward passes on training data to estimate activation statistics.
- **Parameters**: The student is a full larger network. Scaling inputs and outputs by $\sqrt{0.3}$ leaves about 30% of a layer's parameters, which gives the teacher in the widening experiment.
- **Training overhead**: A trained teacher is needed. The student's initial learning rate is about one tenth of the teacher's.

## Training Flow

### Training Flow Steps

1. Train the teacher as usual.
2. Widen it by copying units, or deepen it with identity layers.
3. Add noise to the copies if needed, and train the student with a smaller learning rate.

### Training Flow Code

```python
def replication_map(old_width, new_width):
    extra = random_choice(old_width, size=new_width - old_width, replace=True)
    return concat([arange(old_width), extra])  # every teacher unit must survive at least once

def widen(teacher, new_widths):
    student = copy(teacher)
    input_source = arange(teacher.input_width)
    for layer in teacher.layers:
        is_output = layer is teacher.layers[-1]  # the classes must stay the same
        unit_source = arange(layer.units) if is_output else replication_map(layer.units, new_widths[layer.name])
        copies = bincount(input_source)[input_source]  # divide so the next layer's sum is unchanged
        student[layer.name].weight = layer.weight[input_source][:, unit_source] / copies[:, None]
        student[layer.name].bias = layer.bias[unit_source]  # also batch norm scale and statistics
        input_source = unit_source
    return student

def deepen(layer):  # only for activations where applying them again changes nothing
    inserted = identity_layer(layer.units)  # identity filters for a convolution
    if inserted.has_batch_norm:
        inserted.batch_norm.undo_normalization(activation_statistics(layer, training_data))
    return [layer, inserted]

teacher = train(new_network(), learning_rate=base_rate)
student = widen(teacher, new_widths)  # or replace layers with deepen(layer)
if not uses_dropout(student):
    add_noise_to_all_but_first_copy(student)  # identical units would otherwise stay identical
train(student, learning_rate=base_rate / 10)
```

## Inference Flow

### Inference Flow Steps

1. Run the trained student as an ordinary network; the teacher and the mappings are not needed.

### Inference Flow Code

```python
def predict(student, images):
    return softmax(student(images))
```

## Experiments

### List of Experiments

1. Teacher prediction layers, an earlier approach the authors dropped (Section 2.1)
2. Net2WiderNet against random padding and random initialization (Section 3.2, Figure 4)
3. Net2DeeperNet against random initialization (Section 3.3, Figure 5)
4. Exploring wider and deeper Inception designs (Section 3.4, Figure 6)
5. Learning rate for transformed networks (Appendix A)

## Proofs

### List of Proofs

None in the paper.
