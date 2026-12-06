import os
import json
import pickle
import random
import numpy as np
import blosc2
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import numpy as np

from monai.transforms import (
    Compose, RandAffined, Rand3DElasticd, RandGaussianSmoothd, 
    RandGaussianNoised, RandShiftIntensityd, RandAdjustContrastd, 
    RandSimulateLowResolutiond, RandFlipd, RandCoarseDropoutd, 
    RandBiasFieldd, EnsureTyped
)

def extract_patch(data, start, end, pad_val=0):
    """
    data: (C, Z, Y, X) 형태의 numpy array
    start, end: (Z, Y, X) 형태의 시작/끝 좌표
    pad_val: 패딩 시 사용할 값 (이미지=0, 마스크=-1)
    """
    shape = data.shape[1:]  # (Z, Y, X)
    dims = len(shape)
    
    # 1. 실제 이미지에서 잘라낼 수 있는 유효 범위 계산 (Clamping)
    src_start = [max(0, start[i]) for i in range(dims)]
    src_end = [min(shape[i], end[i]) for i in range(dims)]
    
    # 2. 결과 패치 내에서 이미지가 들어갈 위치 계산
    dst_start = [max(0, -start[i]) for i in range(dims)]
    dst_end = [dst_start[i] + (src_end[i] - src_start[i]) for i in range(dims)]
    
    # 3. 빈 패치 생성 (전체를 패딩값으로 채워둠)
    patch_shape = [data.shape[0]] + [end[i] - start[i] for i in range(dims)]
    patch = np.full(patch_shape, pad_val, dtype=data.dtype)
    
    # 4. 유효 범위의 이미지를 패치에 복사
    patch[:, 
          dst_start[0]:dst_end[0], 
          dst_start[1]:dst_end[1], 
          dst_start[2]:dst_end[2]] = data[:, 
                                          src_start[0]:src_end[0], 
                                          src_start[1]:src_end[1], 
                                          src_start[2]:src_end[2]]
    return patch


class CTGroundingDataset(Dataset):
    def __init__(self, data_dir, embeddings_dir, text_encoder_name, split="train", patch_size=(128, 224, 224), oversample_prob=0.33, multiplier=1,
                embedding_type="global",  # 'global' 또는 'dense'
                global_pool_loc="last", use_text_aug=False, pos_aug_prob=0.0, neg_aug_prob=0.0, json_data_path=None, full_volume=False, use_img_aug=False,
                use_softlabel=False, softlabel_dir=None, center_crop=False, zero_text_embedding=False, use_raw_text=False, parsed_json_data=None,
                use_categorical_embed=False, pathology2idx=None, use_fixed_category=False, use_location_embed=False, segment2idx=None, direct_load_neg_aug=True,
                train_ratio=1.0, seed=42, use_lobe_mask=False, lobe_mask_dir=None, use_prev_stage=False, prev_stage_dir=None, prev_crop_strategy="unaware", fg_crop_mode="jitter",
                split_json_path=None, use_fold=False, fold_idx=0): 
        """
        data_dir: 전처리된 이미지/마스크 데이터 경로 (예: preprocessed_grounding)
        embeddings_dir: 텍스트 임베딩 최상위 경로 (예: dataset/embeddings)
        text_encoder_name: 사용할 텍스트 인코더 폴더명 (예: 'qwen3_4b_voxtell', 'biomedclip_512d')
        embedding_type: 추출해둔 임베딩의 종류. 'global'([D])인지 'dense'([L, D])인지 설정.
        global_pool_loc: dense 임베딩일 때, Global Vector로 쓸 위치. 'last' or 'first'.
        """
        self.split_dir = os.path.join(data_dir, split)
        self.patch_size = np.array(patch_size)
        self.oversample_prob = oversample_prob
        self.embed_dir = os.path.join(embeddings_dir, text_encoder_name)
        self.embedding_type = embedding_type
        self.global_pool_loc = global_pool_loc
        self.full_volume = full_volume

        self.use_lobe_mask = use_lobe_mask
        self.lobe_mask_dir = lobe_mask_dir

        self.split = split
        self.use_img_aug = use_img_aug

        self.use_prev_stage = use_prev_stage
        self.prev_stage_dir = prev_stage_dir
        self.prev_crop_strategy = prev_crop_strategy
        self.fg_crop_mode = fg_crop_mode

        self.use_text_aug = use_text_aug
        self.pos_aug_prob = pos_aug_prob
        self.neg_aug_prob = neg_aug_prob
        self.direct_load_neg_aug = direct_load_neg_aug

        self.use_softlabel = use_softlabel
        self.softlabel_dir = softlabel_dir

        self.center_crop = center_crop
        self.zero_text_embedding = zero_text_embedding

        self.use_fixed_category = use_fixed_category
        self.use_categorical_embed = use_categorical_embed
        self.pathology2idx = pathology2idx or {}

        self.use_location_embed = use_location_embed
        self.segment2idx = segment2idx or {}
        self.num_segments = len(self.segment2idx)

        self.use_raw_text = use_raw_text
        self.text_dict = {}

        if (self.use_location_embed or self.use_categorical_embed or self.use_raw_text) and parsed_json_data is not None:
            for split_key in parsed_json_data.keys():
                for case in parsed_json_data[split_key]:
                    c_name = case["name"].replace(".nii.gz", "")
                    self.text_dict[c_name] = case

        self.pos_info = {}
        self.neg_info = {}
        self.case_forbidden_set = {} # Negative 샘플링 시 배제할 Set
        self.all_findings_list = []  # 전체 [case_name, f_idx] 풀

        # JSON 파일을 로드하여 구조화
        if self.use_text_aug and json_data_path is not None:
            print("🔍 Loading JSON dataset for Text Augmentation (Pos & Neg)...")
            with open(json_data_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            for case in json_data.get("train", []):
                c_name = case["name"].replace(".nii.gz", "")
                
                # 1. Positive Indices 저장
                self.pos_info[c_name] = case.get("positive_indices", {})
                
                # 1-2. Negative Indices 저장 (Direct Load 옵션이 True일 때)
                if self.direct_load_neg_aug:
                    self.neg_info[c_name] = case.get("negative_indices", {})
                
                # 2. Rejection Sampling을 위한 Forbidden Set 및 전체 풀 생성 (기존과 동일)
                forbidden = set()
                incl_pos = case.get("inclusive_positive_indices", {})
                for f_idx, indices_list in incl_pos.items():
                    for pair in indices_list:
                        forbidden.add(f"{pair[0]}_{pair[1]}")
                
                for f_idx in case.get("findings", {}).keys():
                    forbidden.add(f"{c_name}_{f_idx}")
                    self.all_findings_list.append([c_name, f_idx])
                
                self.case_forbidden_set[c_name] = forbidden

        # pkl 파일 수집 로직... (이하 기존 코드 동일)
        base_pkl_files = sorted([f for f in os.listdir(self.split_dir) if f.endswith(".pkl")])

        # 🌟 [신규 추가]: 10-Fold 스플릿 필터링 로직
        # train 또는 val split일 때만 적용 (test 등은 건너뜀)
        if use_fold and self.split in ["train", "val"] and split_json_path is not None:
            with open(split_json_path, 'r', encoding='utf-8') as f:
                fold_data = json.load(f)
            
            fold_key = f"fold_{fold_idx}"
            if fold_key in fold_data:
                # 현재 split("train" 또는 "val")에 해당하는 case 목록 가져오기
                allowed_cases = set(fold_data[fold_key][self.split])
                
                # 파일명에서 case name만 추출하여 allowed_cases에 포함되는지 확인
                filtered_pkls = [
                    f for f in base_pkl_files 
                    if f.replace('.pkl', '').rsplit('_', 1)[0] in allowed_cases
                ]
                
                base_pkl_files = filtered_pkls
                print(f"✅ [Dataset] Fold 적용 완료: {fold_key} / {self.split}")
                print(f"   -> 해당 Fold의 Case 수: {len(allowed_cases)}, 연결된 pkl 수: {len(base_pkl_files)}")
            else:
                print(f"⚠️ [Dataset] Warning: {fold_key} 키를 {split_json_path}에서 찾을 수 없습니다.")

        # 🌟 [추가된 로직]: Training Data 비율(train_ratio)에 따른 부분 샘플링
        if self.split == "train" and train_ratio < 1.0:
            # 1. 고유 Case 추출: {case_name}_{finding_idx}.pkl 가정 하에 '.pkl' 제거 후 마지막 '_' 앞부분을 Case Name으로 추출
            unique_cases = sorted(list(set([f.replace('.pkl', '').rsplit('_', 1)[0] for f in base_pkl_files])))
            
            # 2. 고정된 시드로 셔플링 (다른 부분에 영향을 주지 않도록 상태 저장/복구)
            random_state = random.getstate() 
            random.seed(seed)
            random.shuffle(unique_cases)
            random.setstate(random_state) 
            
            # 3. 지정된 비율만큼 Case 선택
            num_cases_to_use = max(1, int(len(unique_cases) * train_ratio))
            selected_cases = set(unique_cases[:num_cases_to_use])
            
            # 4. 선택된 Case에 해당하는 pkl 파일만 필터링
            base_pkl_files = [f for f in base_pkl_files if f.replace('.pkl', '').rsplit('_', 1)[0] in selected_cases]
            
            print(f"⚠️ [Dataset] 데이터 {train_ratio * 100:.1f}% 추출 적용 (Seed: {seed})")
            print(f"⚠️ [Dataset] 전체 {len(unique_cases)}개 Case 중 {num_cases_to_use}개 Case 선택됨 -> 학습용 pkl 수: {len(base_pkl_files)}")

        self.pkl_files = base_pkl_files * multiplier
        
        if multiplier > 1:
            print(f"⚠️ [Dataset] Multiplier {multiplier}배 적용됨")

        # ==========================================
        # 🌟 MONAI Image Augmentation 파이프라인 구성
        # ==========================================
        # 🌟 EnsureTyped Keys 동적 생성 (prev_mask 포함)
        transform_keys = ["image", "mask"]
        if self.use_lobe_mask:
            transform_keys.append("lobe_mask")
        if self.use_prev_stage:
            transform_keys.append("prev_mask")

        if self.split == "train" and self.use_img_aug:
            # self.image_transforms = Compose([
            #     # ==================================================
            #     # 1. 공간 변환 (형태왜곡은 가장 먼저)
            #     # ==================================================
            #     RandAffined(
            #         keys=["image", "mask"], 
            #         prob=0.2,                                       # 권장: prob=0.2
            #         rotate_range=(np.pi/12, np.pi/12, np.pi/12),
            #         translate_range=(0, 0, 0),
            #         scale_range=(0.1, 0.1, 0.1),
            #         mode=("bilinear", "nearest"),
            #         padding_mode="zeros"
            #     ),
            #     Rand3DElasticd(
            #         keys=["image", "mask"],
            #         prob=0.3,
            #         sigma_range=(10, 21),
            #         magnitude_range=(5, 8),
            #         mode=("bilinear", "nearest"),
            #         padding_mode="zeros"
            #     ),

            #     # ==================================================
            #     # 2. 형태적 블러링 및 해상도 저하 (Low-pass Filters)
            #     # ==================================================
            #     RandSimulateLowResolutiond(keys=["image"], prob=0.15, zoom_range=(0.5, 1.0)),    # 권장: prob=0.15
            #     RandGaussianSmoothd(keys=["image"], prob=0.1, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),  # 권장: prob=0.1

            #     # ==================================================
            #     # 3. 명암 및 대비 조절 (픽셀 값의 분포 변환)
            #     # ==================================================
            #     RandScaleIntensityd(keys=["image"], factors=0.25, prob=0.15), # 권장: prob=0.15
            #     RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.15), # 권장: prob=0.15
            #     RandAdjustContrastd(keys=["image"], gamma=(0.7, 1.5), prob=0.15), # 권장: prob=0.15

            #     # ==================================================
            #     # 4. 가우시안 노이즈 (🌟 반드시 모든 변환이 끝난 맨 마지막에 적용)
            #     # ==================================================
            #     RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.1), # 권장: 0.15
                
            #     # 최종 Tensor 변환
            #     # EnsureTyped(keys=["image", "mask"], track_meta=False)
            #     EnsureTyped(keys=transform_keys, track_meta=False)
            # ])
            
            # self.image_transforms = Compose([
            #     # 1. 공간 및 형태 변환 (Spatial)
            #     RandAffined(
            #         keys=transform_keys, prob=0.4,
            #         rotate_range=(np.pi/6, np.pi/6, np.pi/6),  # nnUNet 스타일의 큰 회전
            #         scale_range=(0.3, 0.3, 0.3),               # 0.7 ~ 1.3 스케일링
            #         mode=("bilinear", "nearest"),
            #         padding_mode="zeros"
            #     ),
            #     # Rand3DElasticd(...) # 필요시 활성화 (nnUNet도 기본 설정에선 p=0으로 끌 때가 많음)

            #     # 2. 축 반전 (Mirroring) - nnUNet의 기본 3축 반전
            #     # RandFlipd(keys=transform_keys, spatial_axis=0, prob=0.5),
            #     # RandFlipd(keys=transform_keys, spatial_axis=1, prob=0.5),
            #     # RandFlipd(keys=transform_keys, spatial_axis=2, prob=0.5),

            #     # ==================================================
            #     # 2. 이미지 품질 저하 (Low-pass Filters)
            #     # ==================================================
            #     RandGaussianSmoothd(keys=["image"], prob=0.2, sigma_x=(0.3, 1.5), sigma_y=(0.3, 1.5), sigma_z=(0.3, 1.5)),
            #     RandSimulateLowResolutiond(keys=["image"], prob=0.15, zoom_range=(0.25, 1.0)), # scale(0.25, 1) 반영

            #     # ==================================================
            #     # 3. 명암, 대비, 국소 조명 변환 (Intensity & Contrast)
            #     # ==================================================
            #     RandShiftIntensityd(keys=["image"], offsets=0.5, prob=0.1), # BrightnessAdditive(sigma=0.5) 반영
            #     RandAdjustContrastd(keys=["image"], gamma=(0.5, 2.0), prob=0.4), # Contrast/Gamma Transform 묶음 처리
                
            #     # 누락 보완: Brightness Gradient / Local Gamma를 Bias Field로 유사하게 구현
            #     RandBiasFieldd(keys=["image"], degree=3, coeff_range=(0.0, 0.1), prob=0.3),

            #     # ==================================================
            #     # 4. 가우시안 노이즈 (가장 마지막 픽셀 변환)
            #     # ==================================================
            #     RandGaussianNoised(keys=["image"], prob=0.1, mean=0.0, std=0.1), # variance(0, 0.1) -> std=0.31 정도지만 노이즈 과다 우려로 0.1 유지

            #     # ==================================================
            #     # 5. 형태 훼손 (BlankRectangleTransform)
            #     # ==================================================
            #     RandCoarseDropoutd(
            #         keys=transform_keys, holes=5, spatial_size=(16, 16, 16), 
            #         fill_value=0, prob=0.4  # nnUNet BlankRectangle p=0.4 반영
            #     ),

            #     EnsureTyped(keys=transform_keys, track_meta=False)
            # ])

            self.image_transforms = Compose([
                # -----------------------------------------------
                # 1. Spatial augmentation
                # -----------------------------------------------
                RandAffined(
                    keys=transform_keys,
                    prob=0.4,
                    rotate_range=(
                        np.pi / 6,
                        np.pi / 6,
                        np.pi / 6,
                    ),
                    scale_range=(0.3, 0.3, 0.3),
                    mode=["bilinear"] + ["nearest"] * (len(transform_keys) - 1),
                    padding_mode="zeros",
                ),

                # ----------------------      -------------------------
                # 2. Image degradation
                # -----------------------------------------------
                RandGaussianSmoothd(
                    keys=["image"],
                    prob=0.1,
                    sigma_x=(0.3, 1.5),
                    sigma_y=(0.3, 1.5),
                    sigma_z=(0.3, 1.5),
                ),

                RandSimulateLowResolutiond(
                    keys=["image"],
                    prob=0.15,
                    zoom_range=(0.25, 1.0),
                ),

                # -----------------------------------------------
                # 3. Intensity augmentation
                # -----------------------------------------------
                RandShiftIntensityd(
                    keys=["image"],
                    offsets=0.2,
                    prob=0.1,
                ),

                RandAdjustContrastd(
                    keys=["image"],
                    gamma=(0.7, 1.5),
                    prob=0.2,
                ),

                # -----------------------------------------------
                # 4. Noise
                # -----------------------------------------------
                RandGaussianNoised(
                    keys=["image"],
                    prob=0.1,
                    mean=0.0,
                    std=0.1,
                ),

                # -----------------------------------------------
                # 5. Random image occlusion
                # -----------------------------------------------
                RandCoarseDropoutd(
                    keys=["image"],          # 중요: mask에는 적용 X
                    holes=3,
                    spatial_size=(16, 16, 16),
                    fill_value=0,
                    prob=0.2,
                ),

                EnsureTyped(
                    keys=transform_keys,
                    track_meta=False,
                ),
            ])
        else:
             self.image_transforms = Compose([EnsureTyped(keys=transform_keys, track_meta=False)])

    def __len__(self):
        return len(self.pkl_files)

    def get_text_dim(self):
        """
        [핵심 기능] 첫 번째 샘플의 임베딩 파일을 열어 텍스트 벡터의 차원(D)을 동적으로 확인하고 반환합니다.
        UNet 초기화 시 in_channels에 활용될 수 있습니다.
        """
        if len(self.pkl_files) == 0:
            raise ValueError("데이터셋이 비어 있어 텍스트 임베딩 차원을 확인할 수 없습니다.")

        first_pkl = self.pkl_files[0]
        with open(os.path.join(self.split_dir, first_pkl), 'rb') as f:
            metadata = pickle.load(f)

        base_case_name = metadata["base_case_name"]
        finding_index = metadata["finding_index"]

        pt_path = os.path.join(self.embed_dir, f"{base_case_name}.pt")
        
        if not os.path.exists(pt_path):
            raise FileNotFoundError(f"임베딩 파일을 찾을 수 없습니다: {pt_path}\n먼저 임베딩 추출 스크립트를 실행해주세요.")
            
        # .pt 파일 로드 (딕셔너리 형태: {finding_idx: tensor_embedding})
        embeddings_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
        key = str(finding_index) if str(finding_index) in embeddings_dict else finding_index
        text_emb = embeddings_dict[key]
        
        return text_emb.shape[-1] # 임베딩 벡터의 최종 차원 (예: 512, 128 등)


    def _get_crop_coords(self, shape_zyx, class_locations, prev_metadata=None):
        if self.center_crop:
            center = [shape_zyx[i] // 2 for i in range(3)]

        # 🌟 2순위: 이전 Stage 예측 결과를 활용한 Oversample (우선 적용)
        elif self.use_prev_stage and prev_metadata is not None and prev_metadata.get("num_instances", 0) > 0 and random.random() < self.oversample_prob:
            fg_voxel = None
            
            if self.prev_crop_strategy == "unaware":
                coords = prev_metadata.get("class_locations_unaware", {}).get(1, [])
                if len(coords) > 0:
                    fg_voxel = random.choice(coords)
                    
            elif self.prev_crop_strategy == "aware":
                inst_dict = prev_metadata.get("class_locations_aware", {}).get(1, {})
                if len(inst_dict) > 0:
                    inst_idx = random.choice(list(inst_dict.keys()))
                    coords = inst_dict[inst_idx]
                    if len(coords) > 0:
                        fg_voxel = random.choice(coords)
                        
            elif self.prev_crop_strategy == "centroid":
                cent_dict = prev_metadata.get("instance_centroids", {}).get(1, {})
                if len(cent_dict) > 0:
                    inst_idx = random.choice(list(cent_dict.keys()))
                    fg_voxel = cent_dict[inst_idx]

            # 🌟 fg_voxel이 결정된 후 Crop 위치 설정
            if fg_voxel is not None:
                center = []
                for i in range(3):
                    if shape_zyx[i] <= self.patch_size[i]:
                        # center.append(shape_zyx[i] // 2)
                        half_p = self.patch_size[i] // 2
                        min_center = shape_zyx[i] - self.patch_size[i] + half_p
                        max_center = half_p
                        center.append(random.randint(min_center, max_center))
                    else:
                        # 🌟 새로 추가된 옵션 분기
                        if self.fg_crop_mode == "center":
                            # 무조건 fg_voxel을 정중앙에 고정
                            center.append(int(fg_voxel[i]))
                        else:
                            # 기존 Jittering 로직 (패치 내 랜덤 위치)
                            half_p = self.patch_size[i] // 2
                            img_min_c = half_p
                            img_max_c = shape_zyx[i] - half_p
                            fg_min_c = int(fg_voxel[i]) - half_p + 1
                            fg_max_c = int(fg_voxel[i]) + half_p - 1
                            
                            valid_min = max(img_min_c, fg_min_c)
                            valid_max = min(img_max_c, fg_max_c)
                            if valid_min <= valid_max:
                                center.append(random.randint(valid_min, valid_max))
                            else:
                                center.append(int(fg_voxel[i]))

        # 3순위: 이전 Stage 모델 결과가 없거나 실패 시 기존 GT 기반 Oversample 로직
        if 'center' not in locals():
            if random.random() < self.oversample_prob and 1 in class_locations and len(class_locations[1]) > 0:
                # center = random.choice(class_locations[1])[1:] # [z, y, x]
                # 1. 병변 픽셀 중 하나를 랜덤 선택
                fg_voxel = random.choice(class_locations[1])[1:] # [z, y, x]
                center = []
                
                for i in range(3):
                    if shape_zyx[i] <= self.patch_size[i]:
                        # 볼륨 크기가 패치보다 작거나 같으면 무조건 중앙 
                        center.append(shape_zyx[i] // 2)
                        
                        # half_p = self.patch_size[i] // 2
                        # # 이미지가 패치 안에서 가질 수 있는 중심점(center)의 최소/최대 범위 계산
                        # min_center = shape_zyx[i] - self.patch_size[i] + half_p
                        # max_center = half_p
                        # center.append(random.randint(min_center, max_center))
                    else:
                        half_p = self.patch_size[i] // 2
                        
                        # 조건 A: 패치가 이미지 밖을 벗어나지 않기 위한 Center의 범위
                        img_min_c = half_p
                        img_max_c = shape_zyx[i] - half_p
                        
                        # 조건 B: 선택된 병변(fg_voxel)을 패치 안에 포함하기 위한 Center의 범위
                        # 병변이 [center - half_p, center + half_p] 안에 존재해야 함
                        fg_min_c = fg_voxel[i] - half_p + 1
                        fg_max_c = fg_voxel[i] + half_p - 1
                        
                        # A와 B 조건을 모두 만족하는 교집합 범위 계산
                        valid_min = max(img_min_c, fg_min_c)
                        valid_max = min(img_max_c, fg_max_c)
                        
                        if valid_min <= valid_max:
                            # 유효 범위 내에서 랜덤하게 Center 결정 (병변이 패치 내 랜덤한 위치에 놓이게 됨)
                            center.append(random.randint(valid_min, valid_max))
                        else:
                            # 예외적으로 범위가 어긋나는 경우 (거의 발생하지 않음) 기존처럼 병변 중심
                            center.append(fg_voxel[i])

            else:
                # 4순위: 일반 Random Crop
                center = []
                for i in range(3):
                    if shape_zyx[i] <= self.patch_size[i]:
                        center.append(shape_zyx[i] // 2)

                        # half_p = self.patch_size[i] // 2
                        # min_center = shape_zyx[i] - self.patch_size[i] + half_p
                        # max_center = half_p
                        # center.append(random.randint(min_center, max_center))
                    else:
                        half_p = self.patch_size[i] // 2
                        center.append(random.randint(half_p, shape_zyx[i] - half_p))
        
        center = np.array(center)
        start = center - self.patch_size // 2
        end = start + self.patch_size
        return start, end

    def __getitem__(self, idx):
        pkl_name = self.pkl_files[idx]
        
        # 1. 메타데이터 로드
        with open(os.path.join(self.split_dir, pkl_name), 'rb') as f:
            metadata = pickle.load(f)
        
        # 🌟 분리된 구조에 맞게 base_case_name과 finding_index 추출
        base_case_name = metadata["base_case_name"]
        finding_index = metadata["finding_index"]
        
        # # 2. 좌표 계산 (각 Finding 별로 저장된 class_locations 기반)
        # shape_zyx = metadata["resampled_shape_zyx"]
        # class_locs = metadata.get("class_locations", {})
        # start, end = self._get_crop_coords(shape_zyx, class_locs)
        
        # 3. Blosc2 데이터 로드
        # 이미지는 원본 Case 단위로 공유해서 로드
        img_ds = blosc2.open(os.path.join(self.split_dir, f"{base_case_name}.b2nd"))

        # 🌟 분기 처리: Soft Label 경로 vs 기존 Hard Label 경로
        seg_filename = f"{base_case_name}_{finding_index:02d}_seg.b2nd"
        if self.use_softlabel:
            seg_b2nd = blosc2.open(os.path.join(self.softlabel_dir, seg_filename))
            seg_ds = seg_b2nd[:].transpose(0, 3, 2, 1)
            pad_value = -1.0 # Float형 패딩
        else:
            seg_ds = blosc2.open(os.path.join(self.split_dir, seg_filename))
            pad_value = -1   # Int형 패딩

        # 🌟 이전 Stage 결과 로드
        prev_metadata = None
        prev_patch = None
        prev_centroids = None

        if self.use_prev_stage and self.prev_stage_dir:
            prev_base_name = f"{base_case_name}_{finding_index:02d}"
            
            # 메타데이터 (.pkl)
            prev_pkl_path = os.path.join(self.prev_stage_dir, f"{prev_base_name}.pkl")
            if os.path.exists(prev_pkl_path):
                with open(prev_pkl_path, 'rb') as f:
                    prev_metadata = pickle.load(f)
                    
            # 마스크 (.b2nd)
            prev_b2nd_path = os.path.join(self.prev_stage_dir, f"{prev_base_name}.b2nd")
            if os.path.exists(prev_b2nd_path):
                prev_ds = blosc2.open(prev_b2nd_path)
            else:
                prev_ds = None

        # ==========================================
        # 🌟 분기 처리: Full Volume vs. Random Crop
        # ==========================================
        if self.full_volume:
            # Crop 없이 전체 배열을 바로 로드합니다.
            img_patch = img_ds[:]
            seg_patch = seg_ds[:]
            
            # 모델 입력 채널 차원 [1, Z, Y, X]을 맞추기 위해 확장 (필요 시)
            if img_patch.ndim == 3:
                img_patch = np.expand_dims(img_patch, axis=0)
            if seg_patch.ndim == 3:
                seg_patch = np.expand_dims(seg_patch, axis=0)

            # 🌟 Full Volume 시 이전 마스크 및 Centroids 반환 준비
            if self.use_prev_stage and prev_ds is not None:
                prev_patch = prev_ds[:]
                if prev_patch.ndim == 3: prev_patch = np.expand_dims(prev_patch, axis=0)
                
                if prev_metadata is not None:
                    # 추론 분석을 위해 centroids 정보를 통째로 전달
                    prev_centroids = prev_metadata.get("instance_centroids", {})

        else:
            # 2. 좌표 계산 (기존 Crop 로직 유지)
            shape_zyx = metadata["resampled_shape_zyx"]
            class_locs = metadata.get("class_locations", {})
            # 🌟 이전 메타데이터를 함께 넘겨 Crop 좌표 획득
            start, end = self._get_crop_coords(shape_zyx, class_locs, prev_metadata)
            
            # 4. 패치 추출 및 패딩 적용
            img_patch = extract_patch(img_ds, start, end, pad_val=0)
            seg_patch = extract_patch(seg_ds, start, end, pad_val=pad_value)
            if self.use_prev_stage and prev_ds is not None:
                prev_patch = extract_patch(prev_ds, start, end, pad_val=0)
                if prev_patch.ndim == 3: prev_patch = np.expand_dims(prev_patch, axis=0)

        # 🌟 Lobe Mask 로드 분기
        if self.use_lobe_mask and self.lobe_mask_dir:
            lobe_ds = blosc2.open(os.path.join(self.lobe_mask_dir, f"{base_case_name}.b2nd"))
            if self.full_volume:
                lobe_patch = lobe_ds[:]
                if lobe_patch.ndim == 3:
                    lobe_patch = np.expand_dims(lobe_patch, axis=0)
            else:
                lobe_patch = extract_patch(lobe_ds, start, end, pad_val=0) # 0은 배경
                if lobe_patch.ndim == 3:
                    lobe_patch = np.expand_dims(lobe_patch, axis=0)
        else:
            lobe_patch = None

        # ==========================================
        # 5. 🌟 텍스트 임베딩 로드 (Pos / Neg Augmentation 적용)
        # ==========================================
        target_case_name = base_case_name
        target_f_idx = finding_index
        is_negative = False

        if self.use_text_aug:
            # 1순위: Negative Augmentation 시도
            if random.random() < self.neg_aug_prob:
                is_negative = True
                
                # Direct Load 시도할 Negative 리스트 확보
                neg_list = []
                if self.direct_load_neg_aug:
                    neg_data = self.neg_info.get(base_case_name, {})
                    
                    if isinstance(neg_data, dict):
                        # 1) JSON에 finding_index별 딕셔너리로 저장된 경우 {"0": [...]}
                        neg_list = neg_data.get(str(finding_index), [])
                    elif isinstance(neg_data, list):
                        # 2) JSON에 해당 케이스의 통합 리스트로 저장된 경우 [[...], [...]]
                        neg_list = neg_data
                    else:
                        neg_list = []
                
                # A. Direct Load 방식으로 가져올 수 있는 경우
                if neg_list:
                    chosen_pair = random.choice(neg_list)
                    target_case_name = chosen_pair[0]
                    target_f_idx = chosen_pair[1]
                
                # B. Direct Load를 안 쓰거나 리스트가 비어있는 경우 (Fallback: Rejection Sampling)
                else:
                    forbidden_set = self.case_forbidden_set.get(base_case_name, set())
                    
                    while True:
                        chosen = random.choice(self.all_findings_list)
                        chosen_key = f"{chosen[0]}_{chosen[1]}"
                        
                        if chosen_key not in forbidden_set:
                            target_case_name = chosen[0]
                            target_f_idx = chosen[1]
                            break
            
            # 2순위: Negative 확률을 피한 경우, Positive Augmentation 시도
            elif random.random() < self.pos_aug_prob:
                pos_list = self.pos_info.get(base_case_name, {}).get(str(finding_index), [])
                if pos_list:
                    chosen_pair = random.choice(pos_list)
                    target_case_name = chosen_pair[0]
                    target_f_idx = chosen_pair[1]
        
        # ==========================================
        # 5. 🌟 텍스트 데이터 (임베딩 텐서 or 문자열) 로드
        # ==========================================
        category_idx = -1
        location_multihot = torch.zeros(self.num_segments, dtype=torch.float32) if self.use_location_embed else None
        raw_text = ""
        global_text, dense_text = None, None

        if self.use_location_embed or self.use_categorical_embed or self.use_raw_text:
            case_info = self.text_dict.get(target_case_name, {})
            f_idx_str = str(target_f_idx)
            raw_texts_list = []

            # 🌟 [A] Location 추출 (독립 if)
            if self.use_location_embed:
                segments_list = case_info.get("location", {}).get(f_idx_str, {}).get("segment", [])
                for seg in segments_list:
                    if seg in self.segment2idx:
                        location_multihot[self.segment2idx[seg]] = 1.0
                raw_texts_list.append(", ".join(segments_list))
                
            # 🌟 [B] Categorical 추출 (독립 if)
            if self.use_categorical_embed:
                pathology_list = case_info.get("pathology", {}).get(f_idx_str, [""])
                raw_text_p = ", ".join(pathology_list)
                
                if self.use_fixed_category:
                    cat_str = case_info.get("categories", {}).get(f_idx_str, "")
                    category_idx = self.pathology2idx.get(cat_str, 0)
                    raw_texts_list.append(cat_str)
                else:
                    category_idx = self.pathology2idx.get(raw_text_p, 0)
                    raw_texts_list.append(raw_text_p)

            # 🌟 [C] Raw Text 추출 (독립 if)
            if self.use_raw_text and not (self.use_categorical_embed or self.use_location_embed):
                pathology_list = case_info.get("pathology", {}).get(f_idx_str, [""])
                raw_texts_list.append(", ".join(pathology_list))

            raw_text = " | ".join(raw_texts_list) # 로깅 시 두 텍스트가 모두 보이게 합침
            global_text = torch.zeros(1)
            dense_text = None

        # 🌟 기존의 .pt 임베딩 파일 로드 로직
        pt_path = os.path.join(self.embed_dir, f"{target_case_name}.pt")
        if not os.path.exists(pt_path):
            pt_path = os.path.join(self.embed_dir, f"{base_case_name}.pt")
            target_f_idx = finding_index
            is_negative = False

        embeddings_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
        key = str(target_f_idx) if str(target_f_idx) in embeddings_dict else target_f_idx
        text_emb = embeddings_dict[key].clone().detach().float()
        
        # (기존의 global_text / dense_text 슬라이싱 로직 유지)
        if self.embedding_type == "dense":
            if self.global_pool_loc == "first":
                # [BioViL-T / BERT 계열] - [CLS] 토큰 분리 (자름)
                global_text = text_emb[0, :]  
                dense_text = text_emb[1:, :]  
                
            elif self.global_pool_loc == "last":
                # [Qwen / Causal LM 계열] - 마지막 요약 토큰 분리 (자름)
                global_text = text_emb[-1, :] 
                dense_text = text_emb[:-1, :] 
                
            elif self.global_pool_loc == "first_full":
                # [BioViL-T / BERT 계열] - [CLS]를 Global로 쓰되, Dense에는 전체 시퀀스 유지
                global_text = text_emb[0, :]  
                dense_text = text_emb  
                
            elif self.global_pool_loc in ["last_full", "all", "full"]:
                # [Qwen / Causal LM 계열] - 마지막 토큰을 Global로 쓰되, Dense에는 전체 시퀀스 유지
                global_text = text_emb[-1, :] 
                dense_text = text_emb  
                
            else:
                raise ValueError(f"지원하지 않는 global_pool_loc 값입니다: {self.global_pool_loc}")
        else:
            # 기존 Global 전용 임베딩일 경우
            global_text = text_emb
            dense_text = None

        # 6. Negative일 경우 Mask를 0으로 덮어쓰기
        if is_negative:
            seg_patch[seg_patch > 0] = 0

        # ==========================================
        # 7. 🌟 Image & Mask Dictionary 포맷팅 및 Augmentation 적용
        # ==========================================
        # MONAI transform은 채널 차원 [C, Z, Y, X]을 요구하므로 확장
        if img_patch.ndim == 3:
            img_patch = np.expand_dims(img_patch, axis=0)
        if seg_patch.ndim == 3:
            seg_patch = np.expand_dims(seg_patch, axis=0)

        # 🌟 핵심: Softlabel이면 float32, 아니면 int64로 캐스팅
        mask_dtype = np.float32 if self.use_softlabel else np.int64
        
        item_dict = {
            "image": img_patch.astype(np.float32),
            "mask": seg_patch.astype(mask_dtype) 
        }

        if lobe_patch is not None:
            # MONAI transform에서 label 취급을 받도록 int64 사용 (보간 시 Nearest 사용 필요)
            item_dict["lobe_mask"] = lobe_patch.astype(np.int64)

        if self.use_prev_stage and prev_patch is not None:
            # 보통 이전 마스크 확률값은 모델 입력 채널로 쓰이므로 float32 사용
            item_dict["prev_mask"] = prev_patch.astype(np.float32)

        # Transform 적용 (image, mask, lobe_mask가 동일한 공간 변환을 받음)
        transformed_dict = self.image_transforms(item_dict)

        if self.zero_text_embedding:
            global_text = torch.zeros_like(global_text)
            if dense_text is not None:
                dense_text = torch.zeros_like(dense_text)

        # ==========================================
        # 🌟 [수정] 독립적 Condition Dropout (Independent CFG)
        # ==========================================
        if getattr(self, "split", "train") == "train":
            drop_prob = 0.0  # 각 조건이 지워질 독립 확률 (15%)
            
            # 1. 텍스트(문장) 독립 드롭아웃
            if random.random() < drop_prob:
                if global_text is not None:
                    global_text = torch.zeros_like(global_text)
                if dense_text is not None:
                    dense_text = torch.zeros_like(dense_text)
                    
            # 2. Location (위치) 독립 드롭아웃
            if random.random() < drop_prob:
                if location_multihot is not None:
                    if isinstance(location_multihot, torch.Tensor):
                        location_multihot = torch.zeros_like(location_multihot)
                    else:
                        location_multihot = np.zeros_like(location_multihot)
                        
            # 3. Category (병변) 독립 드롭아웃
            if random.random() < drop_prob:
                category_idx = -1  # 모델 forward에서 마스킹(0벡터) 처리되도록 약속된 값

        return_dict = {
            "image": transformed_dict["image"],
            "mask": transformed_dict["mask"], 
            "global_text": global_text,
            "dense_text": dense_text,
            "text": raw_text,
            "category_idx": category_idx,
            "location_multihot": location_multihot,
            "case_name": f"{base_case_name}_{finding_index:02d}"
        }

        if self.use_lobe_mask:
            return_dict["lobe_mask"] = transformed_dict["lobe_mask"]
            
        if self.use_prev_stage and "prev_mask" in transformed_dict:
            return_dict["prev_mask"] = transformed_dict["prev_mask"]
            # Full Volume 추론을 위해 Centroids 정보도 반환 사전에 포함
            if prev_centroids is not None:
                return_dict["prev_centroids"] = prev_centroids

        return return_dict

# 🌟 배치를 묶어주는 Custom Collate Function
def grounding_collate_fn(batch):
    images = torch.stack([item["image"] for item in batch])
    masks = torch.stack([item["mask"] for item in batch])
    global_texts = torch.stack([item["global_text"] for item in batch])
    case_names = [item["case_name"] for item in batch]
    
    # 🌟 통합: 문자열 리스트와 카테고리 인덱스 텐서를 모두 생성
    raw_texts = [item.get("text", "") for item in batch]
    category_indices = torch.tensor([item.get("category_idx", -1) for item in batch], dtype=torch.long)

    # Dense 텍스트 처리를 위한 분기
    dense_texts_list = [item["dense_text"] for item in batch]
    
    # 🌟 Location Multi-hot 텐서 스택
    if batch[0].get("location_multihot") is not None:
        location_multihots = torch.stack([item["location_multihot"] for item in batch])
    else:
        location_multihots = None

    if "lobe_mask" in batch[0]:
        lobe_masks = torch.stack([item["lobe_mask"] for item in batch])
    else:
        lobe_masks = None

    # 🌟 prev_mask 처리
    prev_masks = torch.stack([item["prev_mask"] for item in batch]) if "prev_mask" in batch[0] else None
    
    # 🌟 prev_centroids (리스트 형태 유지, 각 원소는 dict)
    prev_centroids = [item["prev_centroids"] for item in batch if "prev_centroids" in item]
    if len(prev_centroids) == 0:
        prev_centroids = None

    # return dict에 추가
    result_dict = {
            "image": images, "mask": masks, "global_text": global_texts,
            "dense_text": None, "attention_mask": None, "case_name": case_names,
            "text": raw_texts,             
            "category_idx": category_indices,
            "location_multihot": location_multihots 
        }

    if lobe_masks is not None:
        result_dict["lobe_mask"] = lobe_masks

    if prev_masks is not None:
        result_dict["prev_mask"] = prev_masks
        
    if prev_centroids is not None:
        result_dict["prev_centroids"] = prev_centroids

    if dense_texts_list[0] is None:
        return result_dict
    else:
        padded_dense_texts = pad_sequence(dense_texts_list, batch_first=True, padding_value=0.0)
        B, max_L, D = padded_dense_texts.shape
        attention_mask = torch.zeros((B, max_L), dtype=torch.float32)
        for i, text_tensor in enumerate(dense_texts_list):
            attention_mask[i, :text_tensor.shape[0]] = 1.0  
            
        return {
            "image": images, "mask": masks, "global_text": global_texts,
            "dense_text": padded_dense_texts, "attention_mask": attention_mask, "case_name": case_names,
            "text": raw_texts,             # 🌟 포함
            "category_idx": category_indices # 🌟 포함
        }