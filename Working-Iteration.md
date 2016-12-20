### Set up your environment

On managed machines(including CUDA) without sudo privilege:

1. Use Python3 only
2. Install virtualenv/venv
3. Create a virtual environment and activate it. So we don't mess with system distributed binary/packages.
4. Install numpy and Theano.
5. Put [cudnn](https://developer.nvidia.com/cudnn) library onto your library search path.
6. Configure Theano by putting the .theanorc file into your home directory.
5. Local data set upon request(MNIST, CIFAR10/100, SVHN and ImageNet).

.theanorc

    [global]
    device = gpu
    floatX = float32
    optimizer_including="local_ultra_fast_sigmoid"

    [nvcc]
    flags=-D_FORCE_INLINES
    optimizer_including=cudnn

### Track your progress on Trello
About work flow on Trello:

1. Task/card assigned to you and awaiting is put in the **todo** list.
2. Read the spec in the task to make sure everything is there. Ask if anything is not clear.
3. When you have capacity, move card in the **todo** list to **doing** and start working on that task.
4. Go through Steps on Github and Travis.
5. when you're done, move your card to **done**, create a **pull request** and add a comment with the link to the pull request to the card.
6. Move your card to **verified** if everything is OK.

### Steps on GitHub and Travis
Note about git/GitHub and Travis work flow:

1. Keep your master **sync** with pipehappy1/master.
2. Work your feature out on your **feature branch**.
3. Write unit test, make sure your code passes it.
4. Check your feature branch on Travis and make sure it works there too.
5. When you're done. Commit your update, **rebase** your feature branch onto master if master is updated since you last check out.
6. Push your feature branch.
7. Create a pull request from pipehappy1/master to your feature branch. 