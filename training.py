import torch
import timm
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights, swin_v2_t, Swin_V2_T_Weights, resnet50, ResNet50_Weights 
from torchvision.transforms import v2
from torchvision import datasets
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score, classification_report, average_precision_score
from sklearn.model_selection import train_test_split
from datetime import datetime
from time import perf_counter
from matplotlib import pyplot as plt
import torch.optim as optim
from pathlib import Path
from torchinfo import summary
import os
import threading
import subprocess
import psutil
import time
min_valid_loss = np.inf



class CodeMonitor():
    def __init__(self, interval, file_name, parent_thread):
        self.interval = interval
        self.file_name = file_name
        self.running = False
        self.parent_thread = parent_thread
        pid = os.getpid()
        self.start_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.perf_proc = subprocess.Popen(["perf","stat","-I","60000","-p",str(pid),"-d","-x",",","-o", f"{self.start_timestamp}perfstats.txt"])
        self.epoch = 0
        with open(f"./{self.start_timestamp}{self.file_name}", "w") as file:
            print("Timestamp, epoch, temp,cpu %,rss",file = file)
        
        with open(f"./{self.start_timestamp}Power.csv", "w") as file:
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
            with open(f"./{self.start_timestamp}Power.csv", "a") as file:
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
        




def trainModel(op_type,
               model_type,
               epochs, batch_size,
               lr,
               threshold = 0.15,
               weight_decay = .01,
               momentum = 0,
               run = 1,
               layers_removed = 0,
               isDistribution = False,
               train_dist = .7):
    monitor_running = False
    timestampString = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    try:
        with open(f"{timestampString}trainingResults.txt", "w") as file:
            print("run" + str(run), file=file)
            print("layers removed", layers_removed, file=file)
            current_datetime = datetime.now()
            print(" ", file=file)
            print(timestampString, file=file)

        global min_valid_loss

        imagesize = 224

        # Transformations similar to the images in https://pytorch.org/vision/2.0/models/generated/torchvision.models.resnet50.html
        transformer = v2.Compose([
            v2.Resize([imagesize,imagesize]),
            v2.ToImage(), 
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        transformTraining = v2.Compose([
            v2.Resize((imagesize, imagesize)),
            v2.RandomRotation(15),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 0.7))], p=0.15),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        if isDistribution:
            fullset = datasets.ImageFolder(root='RefugeTrainVal', transform=transformer)
            focused_dataset = datasets.ImageFolder(root='focusedtrainvalimages', transform=transformTraining)
            fullSetAug = datasets.ImageFolder(root='RefugeTrainVal', transform=transformTraining)   
            
            
            targets = fullset.targets
            focusedtargets = focused_dataset.targets
            
            trainindices, valindices = train_test_split(
                range(len(fullset)),
                test_size =1-train_dist,
                stratify = targets,
                random_state = 55)
            
            trainset = Subset(fullSetAug, trainindices)
            trainsetfocus = Subset(focused_dataset, trainindices)
            trainingSet = torch.utils.data.ConcatDataset([trainsetfocus,trainset])
            
            validSet = Subset(fullset, valindices)
            
            labels = []
            labels.extend(torch.tensor(focusedtargets)[trainset.indices])
            labels.extend(torch.tensor(targets)[trainsetfocus.indices])
        else:
            trainingSet1 = datasets.ImageFolder(root='REFUGE-Training400/Training400', transform=transformTraining)
            focused_dataset1 = datasets.ImageFolder(root='focusedImages', transform=transformTraining)
            trainingSet = torch.utils.data.ConcatDataset([focused_dataset1,trainingSet1])
            labels = []
            labels.extend(focused_dataset1.targets)
            labels.extend(trainingSet1.targets)
            
            validSet = datasets.ImageFolder(root='REFUGE-Validation400/REFUGE-Validation400', transform=transformer)

        label_counts = np.bincount(labels)

        # Given augmentation this is no longer 40 and 360
        glaucoma_count = label_counts[0]
        nonglaucoma_count =label_counts[1]
        total = glaucoma_count + nonglaucoma_count

        weight_glaucoma = total / (2.0 * glaucoma_count)
        weight_nonglaucoma = total / (2.0 * nonglaucoma_count)

        weights = []
        for label in labels:
            if(label == 0):
                weights.append(weight_glaucoma)
            else:
                weights.append(weight_nonglaucoma)

        weights = torch.tensor(weights)

        sampler = WeightedRandomSampler(weights,len(weights), True)

        trainLoader = DataLoader(trainingSet, batch_size=batch_size, sampler=sampler)
        validLoader = DataLoader(validSet,batch_size=batch_size, shuffle=False)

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
            print(num_ftrs)
            
        if model_type == "resnetv2_50x1_bit":
            model = timm.create_model('resnetv2_50x1_bit', pretrained=True, num_classes=2)

        if model_type == "swin_v2_t":
            model  = swin_v2_t(weights=Swin_V2_T_Weights.DEFAULT)
            model.head = nn.Linear(model.head.in_features, 2)

        if model_type == "resnet50":
            model  = resnet50(weights=ResNet50_Weights.DEFAULT)
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, 2) 

        model_info = summary(model, verbose=0)
        print(f"Total Parameters: {model_info.total_params:,}")
        # Use cuda when it is usable
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        if(op_type == "SGD"):
            # Use gradient descent to optimize
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        elif(op_type == "Adam"):
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        else: 
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=[0.9, 0.999], weight_decay=weight_decay)
        


        TMax = epochs * len(trainLoader)

        # used to make the learning rate gradually lower (according to https://arxiv.org/pdf/1711.05101 it is the best one to use)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TMax, eta_min=5e-6)
        start_time = perf_counter()
        if isDistribution:
            monitor_file_name = 'MonitorRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'.csv'
        else:
            monitor_file_name = 'MonitorRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'.csv'

        print("Monitor Starting")
        main_thread =threading.get_native_id()
        monitor = CodeMonitor(60,monitor_file_name, main_thread)
        monitor_running = True
        monitor.start()
        
        model.train()
        min_valid_loss = np.inf
        max_glaucoma_f1 = 0
        current_train_loss = 0
        current_valid_loss = 0
        current_epoch = 0
        curr_label_items = []
        curr_training_accuracy = 0
        curr_validation_accuracy = 0
        curr_pred_items = []
        curr_pred_scores = []
        
        training_time = 0
        training_losses = []
        validation_losses =[]
        image_count = 0
        correct_results = 0
        image_count2 = 0
        correct_results2 = 0
        counter = 0
        min_valid_loss= np.inf
        extra_time = 0
        if isDistribution:
            PATH = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+"traindist"+str(train_dist)+model_type+str(lr)+'.pth'
        else:
            PATH = './'+timestampString+'modelRun'+str(run)+"remove"+str(layers_removed)+model_type+str(lr)+'.pth'

        for epoch in range(epochs):
                preditems =[]
                labelitems = []
                model.train() 
                running_loss = 0.0
                valid_loss = 0.0
                image_count = 0
                correct_results = 0
                image_count2 = 0
                correct_results2 = 0
                predscores =[]

                for i, data in enumerate(trainLoader):
                    images, labels = data
                    images = images.to(device)
                    labels = labels.to(device)
                    loss_function = nn.CrossEntropyLoss() 

                    optimizer.zero_grad()  
                    # Forward pass
                    outputs = model(images)
                    cross_entropy_loss = loss_function(outputs, labels)

                    # Backward pass and optimization
                    cross_entropy_loss.backward()
                    optimizer.step()
                    scheduler.step()
                    running_loss += cross_entropy_loss.item()
                    
                    batch_image_count = len(images)
                    image_count +=batch_image_count
                    
                    probability = torch.softmax(outputs, dim=1)
                    probability_glaucoma = probability[:, 0]  
        
                    predicted = outputs.argmax(dim=1)

                    correct_results += predicted.eq(labels.data.view_as(predicted)).cpu().sum()
                    if torch.isnan(cross_entropy_loss):
                        print("Loss is NaN!")
                        break
            
                with torch.no_grad():
                    model.eval() 
                    for i, data2 in enumerate(validLoader):
                        images2, labels2 = data2
                        images2 = images2.to(device)
                        # The ground truth labels for the images
                        labels2 = labels2.to(device)
                        outputs2 = model(images2)
                        
                        cross_entropy_loss2 = loss_function(outputs2, labels2)
                        valid_loss += cross_entropy_loss2.item()
                        
                        
                        
                        batch_image_count2 = len(images2)
                        image_count2 +=batch_image_count2
                        probability2 = torch.softmax(outputs2, dim=1)
                        probability_glaucoma2 = probability2[:, 0] 
                        predicted2 = outputs2.argmax(dim=1)
                        correct_results2 += predicted2.eq(labels2.data.view_as(predicted2)).cpu().sum()
                        preditems.extend(predicted2.cpu().numpy())
                        labelitems.extend(labels2.cpu().numpy())
                        predscores.extend(probability_glaucoma2.detach().cpu().numpy())
                
                training_accuracy = correct_results/image_count 
                validation_accuracy = correct_results2/image_count2
                labelbin = (np.array(labelitems) == 0).astype(int)
                avg_pre = average_precision_score(labelbin, np.array(predscores))
                glaucoma_f1 = f1_score(labelitems, preditems, pos_label=0)

                training_losses.append(running_loss/len(trainLoader))
                validation_losses.append(valid_loss/len(validLoader))
                print(f'Epoch [{epoch+1}/{epochs}], Training Loss: {running_loss/len(trainLoader):.6f} validation loss {valid_loss/len(validLoader):.6f} training acc. {training_accuracy:.6f} validation acc. {validation_accuracy:.6f} glaucoma_f1 {glaucoma_f1:.6f} avg_pre {avg_pre:.6f}')
                if min_valid_loss >= valid_loss:
                    min_valid_loss = valid_loss
                    current_train_loss = running_loss
                    current_valid_loss = valid_loss
                    current_epoch = epoch+1
                    
                    curr_label_items = labelitems
                    curr_training_accuracy = training_accuracy
                    curr_validation_accuracy = validation_accuracy
                    curr_pred_items = preditems
                    curr_pred_scores = predscores
                    torch.save(model.state_dict(), PATH)
     

                monitor.set_epoch(epoch+1)
        end_time = perf_counter()
        monitor_running = False
        monitor.stop()
        
        labelbin = (np.array(curr_label_items) == 0).astype(int) 
        roc_auc = roc_auc_score(labelbin, np.array(curr_pred_scores))
        target_names= ["Glaucoma", "Non-Glaucoma"]
        tn, fp, fn, tp = confusion_matrix(curr_label_items,curr_pred_items).ravel()
        print(" ")
        print("Layers Removed", layers_removed)
        if isDistribution:
            print("Training Distribution", train_dist*100, "%")
        print("Type", op_type, "Model Type", model_type, "Batch Size", batch_size, "Epochs",epochs, "Lr", lr, "momentum", momentum)
        print("Training time", end_time-start_time)

        print(f"Epoch: {current_epoch} Training Accuracy: {curr_training_accuracy:.6f} Validation Accuracy: {curr_validation_accuracy:.6f}, Train Loss: {current_train_loss/len(trainLoader):.6f} , Validation Loss: {current_valid_loss/len(validLoader):.6f}")
        print(classification_report(curr_label_items, curr_pred_items,target_names=target_names))

        print()
        print("A                Predicted")
        print("c            Glaucoma Non-Glaucoma")
        print("t Glaucoma     ", tn, "  ", fp)
        print("u Non-Glaucoma ", fn, "  ", tp)
        print("a")
        print("l")
        print()

        print("AUC", roc_auc)

        with open(f"{timestampString}trainingResults.txt", "a") as file:
            print(" ",file=file)
            print("threshold", threshold, file=file)
            if isDistribution:
                print("Training Distribution", train_dist*100, "%", file=file)
            print(f"Total Parameters: {model_info.total_params:,}", file=file)
            print("Type", op_type, "Model Type", model_type, "Batch Size", batch_size, "Epochs",epochs, "Lr", lr, "momentum", momentum, file=file)
            print("Training time: ", end_time-start_time, file=file)
            print(f"Epoch: {current_epoch} Training Accuracy: {curr_training_accuracy:.6f} Validation Accuracy: {curr_validation_accuracy:.6f}, Train Loss: {current_train_loss/len(trainLoader):.6f} , Validation Loss: {current_valid_loss/len(validLoader):.6f}", file=file)
            print(classification_report(curr_label_items, curr_pred_items,target_names=target_names), file=file)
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

        Path("figures").mkdir(exist_ok=True)
        plt.figure(figsize=(5,3))
        plt.plot(range(1,current_epoch+1), training_losses[0:current_epoch])
        plt.plot(range(1,current_epoch+1), validation_losses[0:current_epoch])
        figure_file_name = (
        f"{timestampString}"
        f"_mdl-{model_type}"
        f"_opt-{op_type}"
        f"_bs{batch_size}"
        f"_lr{lr:.1e}"
        f"_run{run}"
        f"_layersR{layers_removed}"
        f".png"
        )
        plt.savefig(f'figures/'+figure_file_name)
        plt.close()
    finally:
        if monitor_running:
            monitor_running = False
            monitor.stop()

# Best model
for run in range(1, 6):
    trainModel("AdamW", "resnet50", 60, 32, 0.0001, .5, weight_decay=0.01, run =run, layers_removed=0)



