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

    import numpy as np
    import mlbase.networkhelper as N
    import mlbase.activation as act
    import mlbase.loaddata as l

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

After you run the code above, you can see some files saved on disk in directory expdata/ beside the error rate is printed on console.

### Knobs you can turn 

In model complex as neural network, there are so many knobs you can turn for hyper-parameter tuning.
We list commonly seen ones here:
+ kernel size/map size, `N.Conv2d(filter_size=(5,5), subsample=(2,2), output_feature=32)`
+ weight initialization, `init.XavierInit()`
+ learning rate/momentum, `network.learningRate=0.1`
+ weight decay, `network.regulator.weight_decay=0.0005`
+ batch normalization, `N.BatchNormalization()`
+ dropout, 

You need to do `network.build(reload=True)` after you change some of these parameters (The piece `reload=True` ensure we keep the trained parameters). 

### Hopefully, this can get you started to train your model!
