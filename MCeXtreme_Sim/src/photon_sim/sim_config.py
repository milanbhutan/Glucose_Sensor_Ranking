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
    "SDS_3.8mm": 3.8,
    "SDS_4.1mm": 4.1,
}

photon_count = 1e6

background_n = 1.4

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

# Create one large circular detector which will be divided into N concentric ring detectors
det_x_vox = src_x_vox
det_y_vox = src_y_vox
det_z_vox = src_z_vox
det_r_vox = max(sds_mm.values()) * 10 + 1

ring_half_width_mm = 0.1

ring_inner_rad = [
    (value - ring_half_width_mm) 
    for value in sds_mm.values()
]
ring_outer_rad = [
    (value + ring_half_width_mm) 
    for value in sds_mm.values()
]



