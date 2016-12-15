### What is the framework?

The framework is a thin wrapper over Theano to build neural networks.

### What does it provide?

+ classical/latest layers in the neural network
+ stochastic gradient descent optimizer
+ cost function
+ regularization
+ model image on disk(human readable for now)
+ experiment running context(cross validation)
+ experiment monitor/baby sitting
+ result/model reporting

### An example on MNIST

    network = N.Network()
    network.debug = True

    network.setInput(N.RawInput((1, 28,28)))
    network.append(N.Conv2d(feature_map_multiplier=32))
    network.append(act.Relu())
    network.append(N.Pooling())
    network.append(N.Conv2d(feature_map_multiplier=2))
    network.append(act.Relu())
    network.append(N.Pooling())
    network.append(N.Conv2d(feature_map_multiplier=2))
    network.append(act.Relu())
    network.append(N.Pooling())
    network.append(N.Flatten())
    network.append(N.FullConn(input_feature=1152, output_feature=1024))
    network.append(act.Relu())
    network.append(N.FullConn(input_feature=1024, output_feature=10))
    network.append(N.SoftMax())

    network.build()

    trX, trY, teX, teY = l.load_mnist()

    for i in range(5000):
        print(i)
        network.train(trX, trY)
        print(1 - np.mean(np.argmax(teY, axis=1) == np.argmax(network.predict(teX), axis=1)))
