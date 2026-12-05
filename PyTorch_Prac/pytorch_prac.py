import torch

#Tensor : A tensor is a multi dimentional matrix containing elements of a single data type

x = torch.empty(1)
y = torch.empty(2,3) #Any dimentioanl anything

z = torch.randn(5,5,5,5) #Any dimentional filled with random numbers
zeros , ones = torch.zeros(4,3) , torch.ones(3,4) #Filled with ones or zeros

x.shape #Tells te shape
x.size(0) #Tells the specific dimention of the shape

#requires_grad = True , as a argument in a tensor , this tells pytorch to calc the gradient at each step (Imp for back prop later on)

X = torch.tensor([5,4,3] , dtype=torch.float32 , requires_grad=True)

#Operations on tensor
x , y = torch.ones(2,2) , torch.rand(2,2)
z1 = x + y
z2 = x - y
z3 = x*y #element wise
z4 = x/y

#Slicling
x = torch.randn(5,3)
x[: , 1] , x[1 , :] , x[1,1].item() #With .itm it gives the float value

#Reshaping
x = torch.randn(4,4)
y = x.view(16)
z = x.view(-1,8) #The -1 tells it to automatically fill it with appropriate dimention

#Working with Numpy

a = torch.ones(5)
b = a.numpy() #converts it into numpy ndarry

import numpy as np
a = np.ones(5)
b = torch.from_numpy(a) #Shared memory location
c = torch.tensor(a) #Different memory location

#GPU Support : By default all tensors are on CPU but we can move them to GPU

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x = torch.rand(2,2).to(device) #Moves the tensor to the device
x = torch.rand(2,2, device=device) #Directly create on GPU

#Autograd
x = torch.randn(3 , requires_grad=True)
y = x+2
#y was created as a resut of an operation, so it has a grad_fn attribute
#In x it is none as its creates by us
#grad_fn: function tha has created the tensor
y.grad_fn

#CAREFUL!! backward() accumlates the gradients for this tensor inot .grad attribute
#So at each iteration we clear the gradietns using smtg like optimizer.zero_grad()

#Sometimes like during evaluation we dont wanna track operations so we use 3 ways
#x.requires_grad_(False)

a = torch.randn(2,2)
b = (a*a).sum()
(a.requires_grad , b.grad_fn)

a.requires_grad_(True)
b = (a*a).sum()
(a.requires_grad , b.grad_fn)

#.detach(): get a new Tensor with the same content but no gradient computation

a = torch.randn(2,2, requires_grad=True)
b = a.detach()

#wrap in "with torch.no_grad():"
a = torch.randn(2,2,requires_grad=True)

with torch.no_grad():
    b = a**2
    b.requires_grad #False

def lin_reg():

    x = torch.tensor([3.75, 9.51, 7.32, 5.99, 1.56, 1.56, 0.58, 8.66, 6.01, 7.08,
                  0.21, 9.70, 8.32, 2.12, 1.82, 1.83, 3.04, 5.25, 4.32, 2.91], dtype=torch.float32)
    y = torch.tensor([12.86, 29.25, 21.94, 17.86, 11.10, 8.56, 6.55, 24.51, 19.21, 22.87,
                  3.80, 29.81, 24.90, 9.86, 8.65, 12.35, 12.58, 16.54, 17.03, 10.44], dtype=torch.float32)

    #Linear Regression formula -> h(x;th,th0) = th@x + th0
    #Data is given to us as (x,y)
    
    th = torch.tensor([0] , dtype=torch.float32 , requires_grad=True)
    th0 = torch.tensor([0] , dtype=torch.float64 , requires_grad=True)

    def forward(X):
        return th*X + th0
    def loss(y, y_hat):
        return ((y-y_hat)**2).mean()

    X_test = torch.tensor([5.0] , dtype=torch.float32)
    print(f"Pred pre trained: f({X_test}) = {forward(X_test).item()}")

    #Training
    lr = 0.01
    n_epoch = 1000

    for epoch in range(1,n_epoch+1):
        #Prediction
        y_hat = forward(x)

        #Loss
        l = loss(y , y_hat)
        #Calculate gradients = backward pass
        l.backward()

        #Gradient decent
        with torch.no_grad():
            th -= lr * th.grad
            th0 -= lr * th0.grad

        #Set the grad back to zero
        th.grad.zero_()
        th0.grad.zero_()

        if epoch%100 == 0:
            print(f"epoch {epoch} : th = {th.item()}, th0 = {th0.item()}, loss = {l.item()}")

    print(f'Pred after training: f({X_test}) = {forward(X_test).item()}')

# Model , Loss and Optimizer
#Typical pytorch pipeline looks like this:
#1) Design model (input, output, forward pass with different layers)
#2) Construct loss and optimizer
#3) Training loop:
#   Forward = compute predictions and loss ; Backward = Compute grads ; Update Weights

#Creating a Neural Network using this
#First Neural Net

def first_nn():
    import torch
    import torch.nn as nn
    import torchvision
    import torchvision.transforms as transforms
    import matplotlib.pyplot as plt

    #Device config
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #Hyper params
    input_size = 784 #28 by 28
    hidden_size = 500
    num_classes = 10
    num_epochs = 2
    batch_size = 100
    lr = 0.001

    #MNIST Dataset
    train_dataset = torchvision.datasets.MNIST(root='./data' , train=True, transform=transforms.ToTensor(), download=True)
    test_dataset = torchvision.datasets.MNIST(root='./data' , train=False , transform=transforms.ToTensor())

    #Data loader
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset , batch_size=batch_size , shuffle=True)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset , batch_size=batch_size , shuffle=False)

    examples = iter(test_loader)
    example_data , example_targets = next(examples)

    for i in range(6):
        plt.subplot(2,3,i+1)
        plt.imshow(example_data[i][0] , cmap="gray")
    #plt.show()

    #Now now now lets create out FCFFNN with one hl
    class NeuralNet(nn.Module):
        def __init__(self , input_size , hidden_size , num_classes):
            super(NeuralNet , self).__init__()
            self.l1 = nn.Linear(input_size , hidden_size)
            self.relu = nn.ReLU()
            self.l2 = nn.Linear(hidden_size , num_classes)

        def forward(self , x):
            out = self.l1(x)
            out = self.relu(out)
            out = self.l2(out)
            #No activatoin or softmax at end
            return out

    model = NeuralNet(input_size , hidden_size , num_classes).to(device)

    #Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters() , lr=lr)

    #Train the model
    n_total_steps = len(train_loader)

    for epoch in range(1,num_epochs+1):
        for i, (image, labels) in enumerate(train_loader):
            #original shape: [100, 1, 28,28] --> reshape: [100,784]
            image = image.reshape(-1, 784).to(device)
            labels = labels.to(device)

            #Forward pass and loss calc
            outputs = model(image)
            loss = criterion(outputs , labels)

            #Backward and optimize
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if i % 100 == 0:
                print(f'Epoch [{epoch}/{num_epochs}] , Step [{i}/{n_total_steps}], Loss: {loss.item()}')

    with torch.no_grad():
        n_correct = 0
        n_samples = len(test_loader)

        for images, labels in test_loader:
            images = images.reshape(-1,784).to(device)
            labels = labels.to(device)

            outputs = model(images)

            #max returns (output_val , index)
            _, predicted = torch.max(outputs , 1)
            n_correct += (predicted == labels).sum().item()

        acc = n_correct/n_samples
        print(f"Accuracy of the network on the {n_samples} test images: {100*acc}%")
first_nn()