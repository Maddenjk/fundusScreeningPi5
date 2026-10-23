
import torch
import timm
from torchvision.models import  mobilenet_v3_small, MobileNet_V3_Small_Weights, swin_v2_t, Swin_V2_T_Weights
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

fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
roc_aucmob= [0,0,0,0,0]
roc_aucmob = [0,0,0,0,0]

def testModel(op_type, model_type, epochs, batch_size, lr, threshold = 0.15, momentum = 0, run = 1, layers_removed=0,
               isDistribution = False,
               train_dist = .7):
    imagesize = 224
    global fprmob
    global tprmob
    global fprmob
    global tprmob
    global roc_aucmob
    global roc_aucmob

    # Transformations similar to the images in https://pytorch.org/vision/2.0/models/generated/torchvision.models.resnet50.html
    transformer = v2.Compose([
        v2.Resize([imagesize,imagesize]),
        v2.ToImage(), 
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    testSet = datasets.ImageFolder(root='Test400', transform=transformer)
    testLoader = DataLoader(testSet,batch_size=batch_size, shuffle=False)
    

    if isDistribution:
        PATH = './modelRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'.pth'
    else:
        PATH = './modelRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'.pth'
        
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
        
    model.load_state_dict(torch.load(PATH, weights_only=True)) 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval() 
    image_count = 0
    correct_results = 0

    with torch.no_grad():
        image_count = 0
        correct_results = 0
        preditems =[]
        labelitems = []
        predscores = []
        for i, data in enumerate(testLoader):
            images, labels = data

            images = images.to(device)
            # The ground truth labels for the images
            labels = labels.to(device)

            outputs = model(images)
            probability = torch.softmax(outputs, dim=1)
            probability_glaucoma = probability[:, 0]  
            predicted = torch.where(probability_glaucoma >= threshold,
                            torch.zeros_like(labels),
                            torch.ones_like(labels))

            batch_image_count = len(images)
            image_count +=batch_image_count
            correct_results += predicted.eq(labels.data.view_as(predicted)).cpu().sum()
            preditems.extend(predicted.cpu().numpy())
            predscores.extend(probability_glaucoma.detach().cpu().numpy())
            labelitems.extend(labels.cpu().numpy())
        test_accuracy = correct_results/image_count

        labelbin = (np.array(labelitems) == 0).astype(int) 
        roc_auc = roc_auc_score(labelbin, np.array(predscores))
        
        target_names= ["Glaucoma", "Non-Glaucoma"]
        tn, fp, fn, tp = confusion_matrix(labelitems,preditems).ravel()
        fpr, tpr, thresholds = roc_curve(labelbin, np.array(predscores))
        if(model_type == "mobilenet_v3_small"):
            fprmob[run-1].extend(fpr)
            tprmob[run-1].extend(tpr)
            roc_aucmob[run-1] = round(roc_auc,2)
            cm = confusion_matrix(labelitems, preditems)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Glaucoma", "Non-Glaucoma"])
            disp.plot()
            plt.tight_layout()
            if isDistribution:
                plt.savefig("chalcon"+"Run"+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+".png", dpi=300)
            else:
                plt.savefig("chalcon"+"Run"+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+".png", dpi=300)
            plt.close()
        print(" ")
        print("layers removed", layers_removed)
        print("Type", op_type, "Model Type", model_type, "Batch Size", batch_size, "Epochs",epochs, "Lr", lr, "momentum", momentum)
        # print(f"Training Accuracy: {training_accuracy:.6f} Validation Accuracy: {validation_accuracy:.6f}, Train Loss: {current_train_loss/len(trainLoader):.6f}")

        print(f"Test Accuracy: {test_accuracy:.6f}")
        specificity = recall_score(labelitems, preditems, pos_label=1)
        sensitivity = recall_score(labelitems, preditems, pos_label=0)
        f1 = f1_score(labelitems, preditems, pos_label=0)
        print(f"Specificity: {specificity}")
        print(f"Sensitivity (Recall): {sensitivity}")
        print(f"F1 score: {f1}")
        print(classification_report(labelitems, preditems,target_names=target_names))

        print()
        print("A                Predicted")
        print("c            Glaucoma Non-Glaucoma")
        print("t Glaucoma     ", tn, "  ", fp)
        print("u Non-Glaucoma ", fn, "  ", tp)
        print("a")
        print("l")
        print()

        print("AUC", roc_auc)

        with open("testingResultsChallenge.txt", "a") as file:
            print("Run ",run, file=file)
            print("Layers removed", layers_removed, file=file)
            print(" ",file=file)
            print("threshold", threshold, file=file)
            print("Type", op_type, "Model Type", model_type, "Batch Size", batch_size, "Epochs",epochs, "Lr", lr, "momentum", momentum, file=file)
            print(f"Test Accuracy: {test_accuracy:.6f}", file=file)
            print(f"Specificity: {specificity}", file=file)
            print(f"Sensitivity (Recall): {sensitivity}", file=file)
            print(f"F1 score: {f1}", file=file)
            print(classification_report(labelitems, preditems,target_names=target_names), file=file)
            print(" ",file=file)
            print("A                Predicted", file=file)
            print("c           Glaucoma Non-Glaucoma ", file=file)
            print("t Glaucoma     ", tn, "  ", fp, file=file)
            print("u Non-Glaucoma ",  fn, "  ", tp, file=file)
            print("a", file=file)
            print("l", file=file)
            print(" ",file=file)
            print("AUC", roc_auc, file=file)
            print(" ", file=file)


with open("testingResultsChallenge.txt", "a") as file:
    print("testing", file=file)
    
testModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, 0.04982437193393707, run =1, layers_removed=0)
testModel("AdamW", "swin_v2_t", 60, 32, 0.0001, 0.16182750463485718, run =1, layers_removed=0)
# testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, 0.12919536232948303, run =1, layers_removed=0)
# testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, 0.06354677677154541, run =2, layers_removed=0)
# testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, 0.14611028134822845, run =3, layers_removed=0)
# testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, 0.0883227065205574, run =4, layers_removed=0)
# testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001, 0.10070814937353134, run =5, layers_removed=0)

# plt.figure(figsize=(4,4))
# plt.plot(fprmob[0], tprmob[0], label="MobileNetV3-small Run 1 (AUC="+str(roc_aucmob[0])+")")
# plt.plot(fprmob[1], tprmob[1], label="MobileNetV3-small Run 2 (AUC="+str(roc_aucmob[1])+")")
# plt.plot(fprmob[2], tprmob[2], label="MobileNetV3-small Run 3 (AUC="+str(roc_aucmob[2])+")")
# plt.plot(fprmob[3], tprmob[3], label="MobileNetV3-small Run 4 (AUC="+str(roc_aucmob[3])+")")
# plt.plot(fprmob[4], tprmob[4], label="MobileNetV3-small Run 5 (AUC="+str(roc_aucmob[4])+")")
# 
# plt.plot([0,1], [0,1], 'k--', linewidth=1)
# 
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive Rate")
# plt.legend(loc="lower right")
# plt.tight_layout()
# plt.savefig("rocmobmanip.png", dpi=300)
# plt.close()

# 
# plt.figure(figsize=(4,4))
# plt.plot(fprmob[0], tprmob[0], label="MobileNetV3-small LR1 (AUC="+str(roc_aucmob[0])+")")
# plt.plot(fprmob[1], tprmob[1], label="MobileNetV3-small LR2 (AUC="+str(roc_aucmob[1])+")")
# plt.plot(fprmob[2], tprmob[2], label="MobileNetV3-small LR3 (AUC="+str(roc_aucmob[2])+")")
# plt.plot(fprmob[3], tprmob[3], label="MobileNetV3-small LR4 (AUC="+str(roc_aucmob[3])+")")
# plt.plot(fprmob[4], tprmob[4], label="MobileNetV3-small LR5 (AUC="+str(roc_aucmob[4])+")")
# plt.plot(fprmob[5], tprmob[5], label="MobileNetV3-small LR6 (AUC="+str(roc_aucmob[5])+")")
# plt.plot(fprmob[6], tprmob[6], label="MobileNetV3-small LR7 (AUC="+str(roc_aucmob[6])+")")
# plt.plot(fprmob[7], tprmob[7], label="MobileNetV3-small LR8 (AUC="+str(roc_aucmob[7])+")")
# plt.plot(fprmob[8], tprmob[8], label="MobileNetV3-small LR9 (AUC="+str(roc_aucmob[8])+")")
# plt.plot(fprmob[9], tprmob[9], label="MobileNetV3-small LR10 (AUC="+str(roc_aucmob[9])+")")
# plt.plot(fprmob[10], tprmob[10], label="MobileNetV3-small LR11 (AUC="+str(roc_aucmob[10])+")")
# plt.plot(fprmob[11], tprmob[11], label="MobileNetV3-small LR12 (AUC="+str(roc_aucmob[11])+")")
# 
# plt.plot([0,1], [0,1], 'k--', linewidth=1)
# 
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive Rate")
# plt.legend(loc="lower right")
# plt.tight_layout()
# plt.savefig("rocmobmanip.png", dpi=300)
# plt.close()