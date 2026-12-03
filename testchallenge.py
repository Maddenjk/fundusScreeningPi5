
import torch
import timm
from torchvision.models import  mobilenet_v3_small, MobileNet_V3_Small_Weights, swin_v2_t, Swin_V2_T_Weights, resnet50, ResNet50_Weights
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
from pathlib import Path
import os
import threading
import subprocess
import psutil
import time

fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
roc_aucmob= [0,0,0,0,0]
roc_aucmob = [0,0,0,0,0]

class CodeMonitor():
    def __init__(self, interval, file_name, parent_thread,powerExtraFileNameInfo):
        self.interval = interval
        self.file_name = file_name
        self.running = False
        self.parent_thread = parent_thread
        pid = os.getpid()
        self.start_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.perf_proc = subprocess.Popen(["perf","stat","-I","1000","-p",str(pid),"-d","-x",",","-o", f"{self.start_timestamp}perfstats.txt"])
        self.epoch = 0
        self.powerExtraFileNameInfo = powerExtraFileNameInfo
        with open(f"./{self.start_timestamp}{self.file_name}", "w") as file:
            print("Timestamp, epoch, temp,cpu %,rss",file = file)
        
        with open(f"./{self.start_timestamp}TestPower{powerExtraFileNameInfo}.csv", "w") as file:
            print("Timestamp, epoch, power info",file = file)
    
    def get_output(self, command, args):
        return subprocess.check_output([command, args]).decode("utf-8")
    
    def set_epoch(self, epoch):
        self.epoch = epoch
    
    def monitor(self):
        while self.running:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            process =  psutil.Process(os.getpid())
            # vcgenmd
            temp = self.get_output("vcgencmd", "measure_temp")
            temp = temp.replace("temp=", "").replace("'C\n", "")
            power = self.get_output("vcgencmd", "pmic_read_adc")
            cpu = process.cpu_percent(interval = 1)/4
            # Non-swapped physical memory             
            rss = process.memory_info().rss
            with open(f"./{self.start_timestamp}{self.file_name}", "a") as file:
                print(f"{timestamp},{self.epoch},{temp},{cpu},{rss}",file=file)
            with open(f"./{self.start_timestamp}TestPower{self.powerExtraFileNameInfo}.csv", "a") as file:
                print(f"{timestamp},{self.epoch},{power}",file=file)
            time.sleep(self.interval)
    def start(self):
        self.running  = True
        # Need daemon so killing main thread also stops this thread        
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
    
    def stop(self):
        self.running = False
        self.perf_proc.terminate()
        self.perf_proc.wait()

def testModel(op_type, model_type, epochs, batch_size, lr, timestampString, threshold = 0.15, momentum = 0, run = 1, layers_removed=0,
               isDistribution = False,
               train_dist = .7):
    imagesize = 224
    global fprmob
    global tprmob
    global fprmob
    global tprmob
    global roc_aucmob
    global roc_aucmob

    monitor_running = False
    try:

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
            PATH = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'.pth'
            testfilename = './'+timestampString+'Run'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'testingResultsChallenge.txt'
            model_build_monitor_file_name = 'MonitorModelBuildRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'.csv'
            test_monitor_file_name = 'MonitorTestRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'.csv'
        else:
            PATH = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'.pth'
            testfilename = './'+timestampString+'Run'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'testingResultsChallenge.txt'
            model_build_monitor_file_name = 'MonitorModelBuildRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'.csv'
            test_monitor_file_name = 'MonitorTestRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'.csv'

        print("Model Build Monitor Starting")
        main_thread =threading.get_native_id()
        monitor = CodeMonitor(1,model_build_monitor_file_name, main_thread, "ModelBuild")
        monitor_running = True
        monitor.start()
            
            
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
        monitor_running = False
        monitor.stop()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval() 
        image_count = 0
        correct_results = 0

        print("Testing Monitor Starting")
        main_thread =threading.get_native_id()
        monitor = CodeMonitor(1,test_monitor_file_name, main_thread, "Test")
        monitor_running = True
        monitor.start()
        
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
            end_time = perf_counter()
            monitor_running = False
            monitor.stop()
            test_accuracy = correct_results/image_count

            labelbin = (np.array(labelitems) == 0).astype(int) 
            roc_auc = roc_auc_score(labelbin, np.array(predscores))
            
            target_names= ["Glaucoma", "Non-Glaucoma"]
            tn, fp, fn, tp = confusion_matrix(labelitems,preditems).ravel()
            fpr, tpr, thresholds = roc_curve(labelbin, np.array(predscores))
            fprmob[run-1].extend(fpr)
            tprmob[run-1].extend(tpr)
            roc_aucmob[run-1] = round(roc_auc,2)
            cm = confusion_matrix(labelitems, preditems)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Glaucoma", "Non-Glaucoma"])
            disp.plot()
            plt.tight_layout()
            if isDistribution:
                plt.savefig(timestampString+"chalcon"+"Run"+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+".png", dpi=300)
            else:
                plt.savefig(timestampString+"chalcon"+"Run"+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+".png", dpi=300)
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

            with open(testfilename, "w") as file:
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
    finally:
        if monitor_running:
            monitor_running = False
            monitor.stop()


startTime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")    
testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001,  "2026-10-31_16-43-05", 0.05334620550274849, run =1, layers_removed=0)
testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001,  "2026-10-31_18-18-45", 0.09801606833934784, run =2, layers_removed=0)
testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001,  "2026-10-31_19-54-04", 0.08312652260065079, run =3, layers_removed=0)
testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001,  "2026-10-31_21-29-37", 0.10132861137390137, run =4, layers_removed=0)
testModel("AdamW", "mobilenet_v3_small", 60, 32, 0.0001,  "2026-10-31_23-05-12", 0.06658708304166794, run =5, layers_removed=0)

plt.figure(figsize=(4,4))
plt.plot(fprmob[0], tprmob[0], label="MobileNetV3-small Run 1 (AUC="+str(roc_aucmob[0])+")")
plt.plot(fprmob[1], tprmob[1], label="MobileNetV3-small Run 2 (AUC="+str(roc_aucmob[1])+")")
plt.plot(fprmob[2], tprmob[2], label="MobileNetV3-small Run 3 (AUC="+str(roc_aucmob[2])+")")
plt.plot(fprmob[3], tprmob[3], label="MobileNetV3-small Run 4 (AUC="+str(roc_aucmob[3])+")")
plt.plot(fprmob[4], tprmob[4], label="MobileNetV3-small Run 5 (AUC="+str(roc_aucmob[4])+")")

plt.plot([0,1], [0,1], 'k--', linewidth=1)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{startTime}MobileNetroc.png", dpi=300)
plt.close()

fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
roc_aucmob= [0,0,0,0,0]
roc_aucmob = [0,0,0,0,0]


startTime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  
testModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, "2026-11-01_17-31-02", 0.11952335387468338, run =1, layers_removed=0)
testModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, "2026-11-02_05-18-55", 0.045733071863651276, run =2, layers_removed=0)
testModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, "2026-11-02_17-07-22", 0.03268510103225708, run =3, layers_removed=0)
testModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, "2026-11-03_05-01-24", 0.10463603585958481, run =4, layers_removed=0)
testModel("AdamW", "resnetv2_50x1_bit", 60, 32, 0.0001, "2026-11-03_16-59-53", 0.10410084575414658, run =5, layers_removed=0)

plt.figure(figsize=(4,4))
plt.plot(fprmob[0], tprmob[0], label="BiT Run 1 (AUC="+str(roc_aucmob[0])+")")
plt.plot(fprmob[1], tprmob[1], label="BiT Run 2 (AUC="+str(roc_aucmob[1])+")")
plt.plot(fprmob[2], tprmob[2], label="BiT Run 3 (AUC="+str(roc_aucmob[2])+")")
plt.plot(fprmob[3], tprmob[3], label="BiT Run 4 (AUC="+str(roc_aucmob[3])+")")
plt.plot(fprmob[4], tprmob[4], label="BiT Run 5 (AUC="+str(roc_aucmob[4])+")")

plt.plot([0,1], [0,1], 'k--', linewidth=1)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{startTime}BiTroc.png", dpi=300)
plt.close()

fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
roc_aucmob= [0,0,0,0,0]
roc_aucmob = [0,0,0,0,0]

startTime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  
testModel("AdamW", "swin_v2_t", 60, 32, 0.0001, "2026-11-05_11-53-40", 0.03651471436023712, run =1, layers_removed=0)
testModel("AdamW", "swin_v2_t", 60, 32, 0.0001, "2026-11-06_02-38-09", 0.06899463385343552, run =2, layers_removed=0)
testModel("AdamW", "swin_v2_t", 60, 32, 0.0001, "2026-11-06_17-21-56", 0.13882751762866974, run =3, layers_removed=0)
testModel("AdamW", "swin_v2_t", 60, 32, 0.0001, "2026-11-07_08-05-27", 0.05069783702492714, run =4, layers_removed=0)
testModel("AdamW", "swin_v2_t", 60, 32, 0.0001, "2026-11-07_22-51-13", 0.06788600981235504, run =5, layers_removed=0)

plt.figure(figsize=(4,4))
plt.plot(fprmob[0], tprmob[0], label="SwinV2-Tiny Run 1 (AUC="+str(roc_aucmob[0])+")")
plt.plot(fprmob[1], tprmob[1], label="SwinV2-Tiny Run 2 (AUC="+str(roc_aucmob[1])+")")
plt.plot(fprmob[2], tprmob[2], label="SwinV2-Tiny Run 3 (AUC="+str(roc_aucmob[2])+")")
plt.plot(fprmob[3], tprmob[3], label="SwinV2-Tiny Run 4 (AUC="+str(roc_aucmob[3])+")")
plt.plot(fprmob[4], tprmob[4], label="SwinV2-Tiny Run 5 (AUC="+str(roc_aucmob[4])+")")

plt.plot([0,1], [0,1], 'k--', linewidth=1)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{startTime}Swinroc.png", dpi=300)
plt.close()

fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
roc_aucmob= [0,0,0,0,0]
roc_aucmob = [0,0,0,0,0]

startTime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  
testModel("AdamW", "resnet50", 60, 32, 0.0001, "2026-11-08_18-04-17", 0.09922026842832565, run =1, layers_removed=0)
testModel("AdamW", "resnet50", 60, 32, 0.0001, "2026-11-09_06-06-25", 0.10920009016990662, run =2, layers_removed=0)
testModel("AdamW", "resnet50", 60, 32, 0.0001, "2026-11-09_18-09-01", 0.08189266175031662, run =3, layers_removed=0)
testModel("AdamW", "resnet50", 60, 32, 0.0001, "2026-11-10_06-13-40", 0.09977217018604279, run =4, layers_removed=0)
testModel("AdamW", "resnet50", 60, 32, 0.0001, "2026-11-10_18-20-51", 0.25704658031463623, run =5, layers_removed=0)

plt.figure(figsize=(4,4))
plt.plot(fprmob[0], tprmob[0], label="ResNet-50 Run 1 (AUC="+str(roc_aucmob[0])+")")
plt.plot(fprmob[1], tprmob[1], label="ResNet-50 Run 2 (AUC="+str(roc_aucmob[1])+")")
plt.plot(fprmob[2], tprmob[2], label="ResNet-50 Run 3 (AUC="+str(roc_aucmob[2])+")")
plt.plot(fprmob[3], tprmob[3], label="ResNet-50 Run 4 (AUC="+str(roc_aucmob[3])+")")
plt.plot(fprmob[4], tprmob[4], label="ResNet-50 Run 5 (AUC="+str(roc_aucmob[4])+")")

plt.plot([0,1], [0,1], 'k--', linewidth=1)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{startTime}ResNetroc.png", dpi=300)
plt.close()

fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
fprmob = [[],[],[],[],[]] 
tprmob = [[],[],[],[],[]] 
roc_aucmob= [0,0,0,0,0]
roc_aucmob = [0,0,0,0,0]
