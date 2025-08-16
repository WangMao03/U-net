import torch 
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from model import UNET
from utils import (
    load_checkpoint,
    save_checkpoint,
    get_loaders,
    check_accuracy,
    save_predictions_as_imgs,
)


# 超参数
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 
# DEVICE = "cpu" 
BATCH_SIZE = 1  #训练时可设置为16
NUM_EPOCHS = 100
NUM_WORKERS = 2
IMAGE_HEIGHT = 256   #影像高度（需修改）
IMAGE_WIDTH = 256     #影像宽度（需修改）
PIN_MEMORY = True
LOAD_MODEL = True
TRAIN_IMG_DIR = r"E:\citywater\train"      # 制作好的影像样本的地址
TRAIN_MASK_DIR = r"E:\citywater\train_mask"    # 制作好的影像样本的地址
VAL_IMG_DIR = r"D:\CityWater\Codes\test\north\test"  #（需修改）
VAL_MASK_DIR = r"D:\CityWater\Codes\test\north\test_mask"  #（需修改）

 
def train_fn(loader, model, optimizer, loss_fn, scaler):
    loop = tqdm(loader)
    
    for batch_idx, (data, targets) in enumerate(loop):

        data = data.to(device = DEVICE)
        targets = targets.float().unsqueeze(1).to(device = DEVICE)
        
        #前向传播
        with torch.cuda.amp.autocast():
            predictions = model(data)
            loss = loss_fn(predictions, targets)
            
        #后向传播
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        #进度条展示
        loop.set_postfix(loss = loss.item())        
        
        

def main():
    train_transform = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Rotate(limit=35, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )
    
    val_transforms = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )
    
    model = UNET(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_loader, val_loader = get_loaders(
        TRAIN_IMG_DIR,
        TRAIN_MASK_DIR,
        VAL_IMG_DIR,
        VAL_MASK_DIR,
        BATCH_SIZE,
        train_transform,
        val_transforms,
        NUM_WORKERS,
        PIN_MEMORY,
    )
    
    if LOAD_MODEL:
        load_checkpoint(torch.load(r"D:\CityWater\Codes\my_checkpointCW563_North_2.pth.tar"), model)     #用于预测的模型（根据识别结果需要再更换）
        save_predictions_as_imgs(
            val_loader, model, folder=r"D:\CityWater\Codes\test\north\test_result", device= DEVICE)       #预测好的结果将要的存放地址（需提前创建好，每次换模型均需新建文件夹）
        
        
    
    check_accuracy(val_loader, model, device=DEVICE)
    #
    # scaler = torch.cuda.amp.GradScaler()
    
    
    
    # for epoch in range(NUM_EPOCHS):
    #     train_fn(train_loader, model, optimizer, loss_fn, scaler)
        
    #     # save model
    #     checkpoint = {
    #         "state_dict": model.state_dict(),
    #         "optimizer":optimizer.state_dict(),
    #     }
    #     save_checkpoint(checkpoint)
        
    #     #check accuracy
    #     check_accuracy(val_loader, model, device = DEVICE)
        
    #     #print some examples to a folder
    #     save_predictions_as_imgs(
    #         val_loader, model, folder="E:\\citywater\\saved_images", device= DEVICE    
    #     )
        
    #     print(f"Epoch [{epoch}/{NUM_EPOCHS}]")






 
if __name__ == "__main__":
    main()