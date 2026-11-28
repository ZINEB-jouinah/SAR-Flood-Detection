"""Regenere la carte d'inondation U-Net a seuil 0.70 et ses exports cartographiques.

Execution depuis la racine du projet : python src/finaliser_cartographie.py
Les 102 patches SAR locaux sont necessaires (dataset non distribue sur GitHub).
"""
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
import torch.nn as nn
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'outputs' / 'data'
MAPS = ROOT / 'outputs' / 'maps'
RAW = ROOT / 'data' / 'processed' / 'SAR_Morocco_Dataset' / 'zenodo' / 'Zone1_KsarElKebir'
PATCHES = RAW / 'patches' / 'images'
ORIGINAL = RAW / 'raw' / 'S1_Zone1_KsarElKebir_FLOOD2026.tif'
BACKUP = ROOT / 'data' / 'raw' / 'backup_cartographie_seuil050'
THRESHOLD = 0.70

class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.BatchNorm2d(cout),nn.ReLU(inplace=True),
                                   nn.Conv2d(cout,cout,3,padding=1),nn.BatchNorm2d(cout),nn.ReLU(inplace=True))
    def forward(self,x):return self.block(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1=DoubleConv(2,16); self.enc2=DoubleConv(16,32)
        self.enc3=DoubleConv(32,64);self.enc4=DoubleConv(64,128)
        self.bottleneck=DoubleConv(128,256)
        self.up4=nn.ConvTranspose2d(256,128,2,stride=2);self.dec4=DoubleConv(256,128)
        self.up3=nn.ConvTranspose2d(128,64,2,stride=2);self.dec3=DoubleConv(128,64)
        self.up2=nn.ConvTranspose2d(64,32,2,stride=2);self.dec2=DoubleConv(64,32)
        self.up1=nn.ConvTranspose2d(32,16,2,stride=2);self.dec1=DoubleConv(32,16)
        self.output=nn.Conv2d(16,1,1);self.pool=nn.MaxPool2d(2)
    def forward(self,x):
        e1=self.enc1(x);e2=self.enc2(self.pool(e1));e3=self.enc3(self.pool(e2))
        e4=self.enc4(self.pool(e3));b=self.bottleneck(self.pool(e4))
        d4=self.dec4(torch.cat([self.up4(b),e4],dim=1))
        d3=self.dec3(torch.cat([self.up3(d4),e3],dim=1))
        d2=self.dec2(torch.cat([self.up2(d3),e2],dim=1))
        d1=self.dec1(torch.cat([self.up1(d2),e1],dim=1))
        return self.output(d1)

def load_cpu(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def draw_map(tif_path, out_png, out_pdf):
    """Reprojection vraie en UTM 30N (metres), puis barre d'echelle 2 km."""
    with rasterio.open(tif_path) as src:
        dst_crs='EPSG:32630'
        t,w,h=calculate_default_transform(src.crs,dst_crs,src.width,src.height,*src.bounds)
        projected=np.full((h,w),255,np.uint8)
        reproject(source=rasterio.band(src,1),destination=projected,src_transform=src.transform,
                  src_crs=src.crs,src_nodata=255,dst_transform=t,dst_crs=dst_crs,dst_nodata=255,
                  resampling=Resampling.nearest)
        xmin=t.c;xmax=xmin+w*t.a;ymax=t.f;ymin=ymax+h*t.e
    masked=np.ma.masked_equal(projected,255)
    cmap=ListedColormap(['#e4e9ec','#1774bb']); cmap.set_bad('#ffffff')
    norm=BoundaryNorm([-.5,.5,1.5],2)
    fig=plt.figure(figsize=(12.4,8.8),facecolor='white')
    fig.text(.07,.94,'DETECTION DES ZONES POTENTIELLEMENT INONDEES',fontsize=18,fontweight='bold',color='#173451')
    fig.text(.07,.908,'Ksar El Kebir, Maroc  |  Sentinel-1 SAR (VV/VH)  |  U-Net',fontsize=11,color='#496277')
    ax=fig.add_axes([.11,.20,.72,.67])
    ax.imshow(masked,extent=(xmin,xmax,ymin,ymax),origin='upper',cmap=cmap,norm=norm,
              interpolation='nearest')
    ax.set_aspect('equal')
    ax.set_xlabel('Coordonnee Est (km) — UTM 30N',fontsize=10,labelpad=8)
    ax.set_ylabel('Coordonnee Nord (km) — UTM 30N',fontsize=10,labelpad=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:.0f}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y/1000:.0f}'))
    ax.tick_params(labelsize=9)
    for side in ax.spines.values(): side.set_linewidth(.7);side.set_edgecolor('#72818e')
    ax.legend(handles=[Patch(facecolor='#1774bb',edgecolor='none',label='Inonde (classe 1)'),
                       Patch(facecolor='#e4e9ec',edgecolor='none',label='Non inonde (classe 0)'),
                       Patch(facecolor='#ffffff',edgecolor='#9da8af',label='Hors zone / NoData')],
              loc='upper left',bbox_to_anchor=(1.02,1.00),frameon=False,fontsize=9,borderaxespad=0)
    # Exact scale: projected map units are metres; distances plotted in same axes.
    # Place inside data frame near lower-left with margin.
    dx=xmax-xmin;dy=ymax-ymin
    bar=2000.0
    x0=xmin+0.08*dx;y0=ymin+0.065*dy
    ax.plot([x0,x0+bar],[y0,y0],color='white',linewidth=6,solid_capstyle='butt',zorder=5)
    ax.plot([x0,x0+bar],[y0,y0],color='#1f3442',linewidth=3,solid_capstyle='butt',zorder=6)
    for v,lbl in [(0,'0'),(1000,'1'),(2000,'2 km')]:
        ax.plot([x0+v,x0+v],[y0-0.006*dy,y0+0.006*dy],color='#1f3442',linewidth=1.4,zorder=6)
        ax.text(x0+v,y0+0.012*dy,lbl,ha='center',va='bottom',fontsize=8.5,fontweight='bold',
                color='#173451',bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1),zorder=8)
    ax.annotate('N',xy=(0.96,0.94),xytext=(0.96,0.84),xycoords='axes fraction',
                textcoords='axes fraction',ha='center',fontsize=12,fontweight='bold',color='#173451',
                arrowprops=dict(arrowstyle='-|>',lw=1.6,color='#173451'))
    fig.text(.07,.11,'Classification binaire des probabilites U-Net  |  Seuil = 0,70',fontsize=10,
             color='#173451',fontweight='bold')
    fig.text(.07,.08,'Projection cartographique : WGS84 / UTM zone 30N (EPSG:32630)  |  Barre d\'echelle : 2 km',
             fontsize=9,color='#496277')
    fig.text(.07,.05,'Carte issue du modele; ne remplace pas une validation de terrain. Les pixels blancs sont NoData.',
             fontsize=9,color='#496277')
    fig.savefig(out_png,dpi=220,facecolor='white',bbox_inches='tight')
    fig.savefig(out_pdf,facecolor='white',bbox_inches='tight')
    plt.close(fig)

def main():
    required=[DATA/'sar_tensors.pt',DATA/'sar_normalization.pt',ROOT/'outputs/models/unet_best.pth',ORIGINAL]
    missing=[p for p in required if not p.is_file()]
    if missing:raise FileNotFoundError('Fichiers manquants :\n'+'\n'.join(map(str,missing)))
    files=sorted(PATCHES.glob('*.tif'))
    tensors=load_cpu(DATA/'sar_tensors.pt')
    X=tensors['X_tensor'].float()
    if len(files)!=len(X):
        raise ValueError(f'Patches TIFF: {len(files)}; tensors: {len(X)}. Ne pas continuer: ordre des donnees a verifier.')
    norm=load_cpu(DATA/'sar_normalization.pt')
    mean=norm['mean'].float().reshape(1,2,1,1)
    std=norm['std'].float().reshape(1,2,1,1).clamp_min(1e-6)
    model=UNet().cpu()
    chk=load_cpu(ROOT/'outputs/models/unet_best.pth')
    model.load_state_dict(chk['model_state_dict']);model.eval()
    with rasterio.open(ORIGINAL) as src:
        src_profile=src.profile.copy();orig_transform=src.transform
        h,w=src.height,src.width;crs=src.crs
    psum=np.zeros((h,w),np.float32);counts=np.zeros((h,w),np.uint16)
    with torch.inference_mode():
        for i,f in enumerate(files):
            with rasterio.open(f) as p:
                if p.crs!=crs:raise ValueError(f'CRS different: {f.name}')
                cc,rr=(~orig_transform)*(p.transform.c,p.transform.f)
                col,row=round(cc),round(rr)
                if abs(cc-col)>1e-4 or abs(rr-row)>1e-4:raise ValueError(f'Patch non aligne : {f.name}')
                ph,pw=p.height,p.width
                if not(0<=row<=h-ph and 0<=col<=w-pw):raise ValueError(f'Patch hors image : {f.name}')
            sample=((X[i:i+1]-mean)/std)
            prob=torch.sigmoid(model(sample))[0,0].numpy()
            if prob.shape!=(ph,pw):raise ValueError(f'Dimensions incompatibles : {f.name}')
            psum[row:row+ph,col:col+pw]+=prob
            counts[row:row+ph,col:col+pw]+=1
            if (i+1)%20==0 or i+1==len(files):print(f'Prediction : {i+1}/{len(files)}')
    valid=counts>0
    if not np.any(valid):raise ValueError('Aucun pixel couvert')
    classified=np.full((h,w),255,np.uint8)
    classified[valid]=(psum[valid]/counts[valid]>=THRESHOLD).astype(np.uint8)
    MAPS.mkdir(parents=True,exist_ok=True)
    tiff=MAPS/'flood_detection_map.tif'
    # No modification of published files until all validation steps succeed.
    staging=MAPS/'_verification_seuil070.tif'
    profile=src_profile.copy()
    profile.update(driver='GTiff',count=1,dtype='uint8',nodata=255,compress='deflate')
    with rasterio.open(staging,'w',**profile) as dst:
        dst.write(classified,1)
        dst.update_tags(model='UNet',probability_threshold=str(THRESHOLD),bands='VV,VH',
                        note='Mean of overlapping patch probabilities before threshold')
    out_png=MAPS/'Carte_Inondation_Ksar_El_Kebir_finale.png'
    out_pdf=MAPS/'Carte_Inondation_Ksar_El_Kebir_finale.pdf'
    temp_png=MAPS/'_verification_seuil070.png';temp_pdf=MAPS/'_verification_seuil070.pdf'
    draw_map(staging,temp_png,temp_pdf)
    # Backup original 0.50 files outside Git-tracked outputs/maps.
    BACKUP.mkdir(parents=True,exist_ok=True)
    for p in (tiff,out_png,out_pdf):
        if p.exists():shutil.copy2(p,BACKUP/p.name)
    staging.replace(tiff);temp_png.replace(out_png);temp_pdf.replace(out_pdf)
    water=int((classified==1).sum());dry=int((classified==0).sum());nodata=int((classified==255).sum())
    print('\nTERMINE — Carte au seuil 0,70')
    print('GeoTIFF :',tiff)
    print('PNG :',out_png)
    print('PDF :',out_pdf)
    print('Sauvegardes precedentes :',BACKUP)
    print(f'Pixels : inondes={water:,}, non inondes={dry:,}, NoData={nodata:,}')
    print('Echelle cartographique 2 km calculee dans le systeme projete UTM30N.')
    print('Note: la carte concerne tous les patches; les metriques IoU/Dice portent uniquement sur le test.')
if __name__=='__main__':
    main()
