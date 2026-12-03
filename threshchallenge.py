import torch
import timm
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights, swin_v2_t, Swin_V2_T_Weights, resnet50, ResNet50_Weights
from torchvision.transforms import v2
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score, roc_curve, auc, confusion_matrix, roc_auc_score, classification_report, recall_score, ConfusionMatrixDisplay
from datetime import datetime
from time import perf_counter
from matplotlib import pyplot as plt
import torch.optim as optim


max_Youden = -np.inf
max_thresh = -1
max_sensitivity =-np.inf
max_specificity = -np.inf

fprswi = [[],[],[],[],[]] 
tprswi = [[],[],[],[],[]] 
fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
roc_aucswi= [0,0,0,0,0]
roc_aucmob = [0,0,0,0,0]

def thresholdModel(op_type, model_type, epochs, batch_size, lr, timestampString, momentum = 0, run = 1, layers_removed= 0,
               isDistribution = False,
               train_dist = .7):
    global max_Youden
    global max_thresh
    global max_sensitivity
    global max_specificity
    global fprswi
    global tprswi
    global fprmob
    global tprmob
    global roc_aucswi
    global roc_aucmob

    imagesize = 224

    # Transformations similar to the images in https://pytorch.org/vision/2.0/models/generated/torchvision.models.resnet50.html
    transformer = v2.Compose([
        v2.Resize([imagesize,imagesize]),
        v2.ToImage(), 
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


    testSet = datasets.ImageFolder(root='Test400', transform=transformer)
    testLoader = DataLoader(testSet,batch_size=batch_size, shuffle=False)
    
    current_epoch = 0
    image_count = 0
    correct_results = 0
    
    if isDistribution:
        PATH = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'.pth'
    else:
        PATH = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'.pth'
    if model_type == "mobilenet_v3_small":
        model  = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        outputamount = 576
        if layers_removed >= 1:
            model.features[12]= nn.Identity()
            outputamount = model.features[11].out_channels
        if layers_removed >= 2:
            model.features[11]= nn.Identity()
            outputamount = model.features[10].out_channels
        if layers_removed >= 3:
            model.features[10]= nn.Identity()
            outputamount = model.features[9].out_channels
        if layers_removed >=4:
            model.features[9]= nn.Identity()
            outputamount = model.features[8].out_channels
        if layers_removed >= 5:
            model.features[8]= nn.Identity()
            outputamount = model.features[7].out_channels
        if layers_removed >= 6:
            model.features[7]= nn.Identity()
            outputamount = model.features[6].out_channels
        if layers_removed >= 7:
            model.features[6]= nn.Identity()
            outputamount = model.features[5].out_channels
        if layers_removed >= 8:
            model.features[5]= nn.Identity()
            outputamount = model.features[4].out_channels
        if layers_removed >= 9:
            model.features[4]= nn.Identity()
            outputamount = model.features[3].out_channels
        if layers_removed >= 10:
            model.features[3]= nn.Identity()
            outputamount = model.features[2].out_channels
        if layers_removed >= 11:
            model.features[2]= nn.Identity()
            outputamount = model.features[1].out_channels
        if layers_removed >= 12:
            model.features[1]= nn.Identity()
            outputamount = model.features[0].out_channels

        # Need to get the output back to 576
        if outputamount!=576:
            model.features[12]= nn.Conv2d(outputamount, 576, kernel_size=(1, 1), stride=(1, 1), bias=False)
        num_ftrs = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_ftrs, 2)
        
    if model_type == "resnetv2_50x1_bit":
        model = timm.create_model('resnetv2_50x1_bit', pretrained=True, num_classes=2)

    if model_type == "swin_v2_t":
        model  = swin_v2_t(weights=Swin_V2_T_Weights.DEFAULT)
        model.head = nn.Linear(model.head.in_features, 2)
        
    if model_type == "resnet50":
        model  = resnet50(weights=ResNet50_Weights.DEFAULT)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 2)
        
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.load_state_dict(torch.load(PATH, weights_only=True))
    
    model.eval() 

    with torch.no_grad():
        image_count = 0
        correct_results = 0
        preditems =[]
        labelitems = []
        predscores =[]
        for i, data in enumerate(testLoader):
            images, labels = data

            images = images.to(device)
            # The grun truth labels for the images
            labels = labels.to(device)

            outputs = model(images)
            probability = torch.softmax(outputs, dim=1)
            probability_glaucoma = probability[:, 0]  

            batch_image_count = len(images)
            image_count +=batch_image_count
            labelitems.extend(labels.cpu().numpy())
            predscores.extend(probability_glaucoma.detach().cpu().numpy())

        labelbin = (np.array(labelitems) == 0).astype(int) 

        fpr, tpr, thresholds = roc_curve(labelbin, np.array(predscores))
        indices = np.where(fpr <= 0.15)[0]
        
        best_index = np.argmax(tpr[indices])
        sensitivity_at_specificity = tpr[best_index]
        actual_fpr = fpr[best_index]
        actual_specificity = 1.0 - actual_fpr
        threshold_value = thresholds[best_index]

        print("Run ",run)
        print("Layers Removed", layers_removed)
        print(" ")
        print("Type", op_type, "Model Type", model_type, "Batch Size", batch_size, "Epochs",epochs, "Lr", lr, "momentum", momentum)
        print("threshold", threshold_value)
        print("sensitivity", sensitivity_at_specificity)
        print("specificity", actual_specificity)
        
        if isDistribution:
            filename = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'thresholds.txt'
        else:
            filename = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'thresholds.txt'
        
        with open(filename, "w") as file:
            print("Run ",run, file=file)
            print("Layers Removed", layers_removed, file=file)
            print(" ",file=file)
            print("Type", op_type, "Model Type", model_type, "Batch Size", batch_size, "Epochs",epochs, "Lr", lr, "momentum", momentum, file=file)
            print("threshold", threshold_value, file=file)
            print("sensitivity", sensitivity_at_specificity, file=file)
            print("specificity", actual_specificity, file=file)


# max_Youden = -np.inf
# max_thresh = -1
 
thresholdModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, run =1, layers_removed=0, timestampString="2026-10-31_16-43-05")
thresholdModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, run =2, layers_removed=0, timestampString="2026-10-31_18-18-45")
thresholdModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, run =3, layers_removed=0, timestampString="2026-10-31_19-54-04")
thresholdModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, run =4, layers_removed=0, timestampString="2026-10-31_21-29-37")
thresholdModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, run =5, layers_removed=0, timestampString="2026-10-31_23-05-12")
thresholdModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, run =1, layers_removed=0, timestampString="2026-11-01_17-31-02")
thresholdModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, run =2, layers_removed=0, timestampString="2026-11-02_05-18-55")
thresholdModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, run =3, layers_removed=0, timestampString="2026-11-02_17-07-22")
thresholdModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, run =4, layers_removed=0, timestampString="2026-11-03_05-01-24")
thresholdModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, run =5, layers_removed=0, timestampString="2026-11-03_16-59-53")
thresholdModel("AdamW", "swin_v2_t", 60, 32, 0.0001, run =1, layers_removed=0, timestampString="2026-11-05_11-53-40")
thresholdModel("AdamW", "swin_v2_t", 60, 32, 0.0001, run =2, layers_removed=0, timestampString="2026-11-06_02-38-09")
thresholdModel("AdamW", "swin_v2_t", 60, 32, 0.0001, run =3, layers_removed=0, timestampString="2026-11-06_17-21-56")
thresholdModel("AdamW", "swin_v2_t", 60, 32, 0.0001, run =4, layers_removed=0, timestampString="2026-11-07_08-05-27")
thresholdModel("AdamW", "swin_v2_t", 60, 32, 0.0001, run =5, layers_removed=0, timestampString="2026-11-07_22-51-13")
thresholdModel("AdamW", "resnet50", 60, 32, 0.0001, run =1, layers_removed=0, timestampString="2026-11-08_18-04-17")
thresholdModel("AdamW", "resnet50", 60, 32, 0.0001, run =2, layers_removed=0, timestampString="2026-11-09_06-06-25")
thresholdModel("AdamW", "resnet50", 60, 32, 0.0001, run =3, layers_removed=0, timestampString="2026-11-09_18-09-01")
thresholdModel("AdamW", "resnet50", 60, 32, 0.0001, run =4, layers_removed=0, timestampString="2026-11-10_06-13-40")
thresholdModel("AdamW", "resnet50", 60, 32, 0.0001, run =5, layers_removed=0, timestampString="2026-11-10_18-20-51")
