sds_mm = {
    "SDS_0.5mm": 0.5,
    "SDS_0.8mm": 0.8,
    "SDS_1.1mm": 1.1,
    "SDS_1.4mm": 1.4,
    "SDS_1.7mm": 1.7,
    "SDS_2.0mm": 2.0,
    "SDS_2.3mm": 2.3,
    "SDS_2.6mm": 2.6,
    "SDS_2.9mm": 2.9,
    "SDS_3.2mm": 3.2,
    "SDS_3.5mm": 3.5,
    "SDS_3.5mm": 3.8,
    "SDS_3.5mm": 4.1,
}


glass_thickness_mm = 0.2
epi_thickness_mm = 0.1     
derm_thickness_mm = 1      
sub_thickness_mm = 10      
vox_size_mm = 0.1      

glass_thickness_vox = int(glass_thickness_mm / vox_size_mm)
epi_thickness_vox = int(epi_thickness_mm / vox_size_mm)
derm_thickness_vox = int(derm_thickness_mm / vox_size_mm)
sub_thickness_vox = int(sub_thickness_mm / vox_size_mm)

bot_glass_depth_vox = glass_thickness_vox
bot_epi_depth_vox = epi_thickness_vox + glass_thickness_vox
bot_derm_depth_vox = epi_thickness_vox + derm_thickness_vox + glass_thickness_vox
bot_sub_depth_vox = epi_thickness_vox + derm_thickness_vox + sub_thickness_vox + glass_thickness_vox

vox_x = 300
vox_y = 300
vox_z = bot_sub_depth_vox


src_x_vox = vox_x / 4
src_y_vox = vox_y / 2
src_z_vox = 0

src_x_mm = src_x_vox * vox_size_mm
src_y_mm = src_y_vox * vox_size_mm
src_z_mm = src_z_vox * vox_size_mm

# Create one large circular detector which will be divided into 5 concentric ring detectors
det_x_vox = src_x_vox
det_y_vox = src_y_vox
det_z_vox = src_z_vox
det_r_vox = 31

## Ring Detectors
SDS_1_mm = 1.7
SDS_2_mm = 2.0
SDS_3_mm = 2.3
SDS_4_mm = 2.6
SDS_5_mm = 2.9

SDS_1_vox = round(SDS_1_mm / vox_size_mm)
SDS_2_vox = round(SDS_2_mm / vox_size_mm)
SDS_3_vox = round(SDS_3_mm / vox_size_mm)
SDS_4_vox = round(SDS_4_mm / vox_size_mm)
SDS_5_vox = round(SDS_5_mm / vox_size_mm)

ring_1_inner_rad = SDS_1_mm - 0.1
ring_1_outer_rad = SDS_1_mm + 0.1

ring_2_inner_rad = SDS_2_mm - 0.1
ring_2_outer_rad = SDS_2_mm + 0.1

ring_3_inner_rad = SDS_3_mm - 0.1
ring_3_outer_rad = SDS_3_mm + 0.1

ring_4_inner_rad = SDS_4_mm - 0.1
ring_4_outer_rad = SDS_4_mm + 0.1

ring_5_inner_rad = SDS_5_mm - 0.1
ring_5_outer_rad = SDS_5_mm + 0.1