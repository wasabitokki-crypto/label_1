#!/usr/bin/env python
# -*- coding: utf8 -*-
import codecs
import os

from libs.constants import DEFAULT_ENCODING

TXT_EXT = '.txt'
ENCODE_METHOD = DEFAULT_ENCODING

class YOLOWriter:

    def __init__(self, folder_name, filename, img_size, database_src='Unknown', local_img_path=None, class_list=None):
        self.folder_name = folder_name
        self.filename = filename
        self.database_src = database_src
        self.img_size = img_size
        self.box_list = []
        self.local_img_path = local_img_path
        self.verified = False
        self.class_list = class_list if class_list else []  # 클래스 리스트 초기화

    def add_bnd_box(self, x_min, y_min, x_max, y_max, name, difficult):
        bnd_box = {'xmin': x_min, 'ymin': y_min, 'xmax': x_max, 'ymax': y_max}
        bnd_box['name'] = name
        bnd_box['difficult'] = difficult
        self.box_list.append(bnd_box)

    def bnd_box_to_yolo_line(self, box, class_list=[]):
        x_min = box['xmin']
        x_max = box['xmax']
        y_min = box['ymin']
        y_max = box['ymax']

        x_center = float((x_min + x_max)) / 2 / self.img_size[1]
        y_center = float((y_min + y_max)) / 2 / self.img_size[0]

        w = abs(float((x_max - x_min)) / self.img_size[1])
        h = abs(float((y_max - y_min)) / self.img_size[0])

        # PR387
        box_name = box['name']
        if box_name not in self.class_list:
            self.class_list.append(box_name)

        class_index = self.class_list.index(box_name)

        return class_index, x_center, y_center, w, h

    def save(self, class_list=[], target_file=None):

        out_file = None  # Update yolo .txt
        out_class_file = None   # Update class list .txt

        try:
            if target_file is None:
                out_file = open(
                self.filename + TXT_EXT, 'w', encoding=ENCODE_METHOD)
                classes_file = os.path.join(os.path.dirname(os.path.abspath(self.filename)), "classes.txt")
                out_class_file = open(classes_file, 'w')
            else:
                out_file = codecs.open(target_file, 'w', encoding=ENCODE_METHOD)
                classes_file = os.path.join(os.path.dirname(os.path.abspath(target_file)), "classes.txt")
                out_class_file = open(classes_file, 'w')
        except OSError:
            print(f"Error: 저장 경로가 사라짐.")

        for box in self.box_list:
            class_index, x_center, y_center, w, h = self.bnd_box_to_yolo_line(box, class_list)
            out_file.write("%d %.6f %.6f %.6f %.6f\n" % (class_index, x_center, y_center, w, h))

        # print (classList)
        # print (out_class_file)
        # if "클래스 목록 확인" in self.class_list:
            # out_class_file.close()
            # out_file.close()
            # if os.path.exists(classes_file):
                # os.remove(classes_file)
            # return
        # else:
        for c in self.class_list:
            if c == 0:
                out_class_file.write('\n')
            else:
                out_class_file.write(c+'\n')

        out_class_file.close()
        out_file.close()
        
        # 이번 이미지에서 실제 저장된 라벨(중복 포함, 등장 순서 유지)
        used_labels = [box['name'] for box in self.box_list]
        labels_str = ", ".join(used_labels)

        # 파일명(확장자 없는) 준비
        base_name = os.path.splitext(os.path.basename(self.filename))[0]

        print(f"{base_name:>20} : {labels_str}  Saved!!!")



class YoloReader:

    previous_classes = None  # 이전 클래스 목록 저장을 위한 클래스 변수
    has_printed_missing_message = False  # 메시지 출력 여부 추적
    
    def __init__(self, file_path, image, class_list_path=None):
        # shapes type:
        # [labbel, [(x1,y1), (x2,y2), (x3,y3), (x4,y4)], color, color, difficult]
        self.shapes = []
        self.file_path = file_path

        if class_list_path is None:
            dir_path = os.path.dirname(os.path.realpath(self.file_path))
            self.class_list_path = os.path.join(dir_path, "classes.txt")
        else:
            self.class_list_path = class_list_path

        txt_file_path = os.path.splitext(file_path)[0] + ".txt"
        if os.path.exists(self.class_list_path):
            self.label_hist = None
            classes_file = open(self.class_list_path, 'r')
            
            try:
                with codecs.open(self.class_list_path, 'r', 'utf8') as f:
                    for line in f:
                        line = line.strip()
                        if self.label_hist is None:
                            self.label_hist = [line]
                        else:
                            self.label_hist.append(line)
            except UnicodeDecodeError:
                with codecs.open(self.class_list_path, 'r', 'cp949') as f:
                    for line in f:
                        line = line.strip()
                        if self.label_hist is None:
                            self.label_hist = [line]
                        else:
                            self.label_hist.append(line)

            self.classes = classes_file.read().strip('\n').split('\n')
            
            # ▼▼▼ 추가: classes.txt가 비어있으면 사전목록으로 대체 ▼▼▼
            def _load_lines_from(path):
                try:
                    with codecs.open(path, 'r', 'utf8') as f:
                        return [ln.strip() for ln in f]
                except UnicodeDecodeError:
                    with codecs.open(path, 'r', 'cp949') as f:
                        return [ln.strip() for ln in f]
                except FileNotFoundError:
                    return None

            # classes.txt가 비어있는지 판단 ([''] 혹은 [] 처리)
            _is_empty = True
            if isinstance(self.classes, list):
                for _s in self.classes:
                    if _s.strip():
                        _is_empty = False
                        break

            if _is_empty:
                # 1) 사전 클래스 파일 경로 (프로그램이 사용하는 기본 경로와 동일)
                predef_path = "data\\predefined_classes.txt"

                # 2) 사전 목록 읽기 (없으면 만들고 한 줄짜리 '클래스 목록 확인'이라도 사용)
                predef = _load_lines_from(predef_path)
                if not predef:
                    # 최소 안전 가드
                    os.makedirs(os.path.dirname(predef_path), exist_ok=True)
                    with __builtins__.open(predef_path, "w", encoding="utf-8") as f:
                        f.write("클래스 목록 확인")
                    predef = _load_lines_from(predef_path)

                # 3) 현재 디렉터리의 classes.txt를 사전 목록으로 재생성
                try:
                    with open(self.class_list_path, "w", encoding="utf-8") as outc:
                        for name in predef:
                            outc.write(name + "\n")
                    print(f"classes.txt 가 비어있어 '{predef_path}'로부터 초기화했습니다.")
                except UnicodeDecodeError:
                    with __builtins__.open(self.class_list_path, "w", encoding="cp949") as outc:
                        for name in predef:
                            outc.write(name + "\n")
                    print(f"classes.txt 가 비어있어 '{predef_path}'로부터 초기화했습니다.(cp949)")

                # 4) 메모리의 클래스 목록도 사전 목록으로 교체
                self.classes = list(predef)
                self.label_hist = list(predef)

            # 현재 클래스 목록이 이전 목록과 동일한지 확인
            if YoloReader.previous_classes != self.classes:
                print("classes.txt 파일을 찾았습니다.")
                print("\n------------클래스 목록------------")
                if "클래스 목록 확인" in self.classes:
                    print("클래스 데이터 삭제 후 다시 라벨링")
                else:
                    for item in self.classes:
                        print(item)
                print("-----------------------------------")
                # 이전 목록 업데이트
                YoloReader.previous_classes = self.classes
        else:
            class_file_path = self.class_list_path
            self.class_list_path = "data\\predefined_classes.txt"
            self.label_hist = None
            #classes_file = open(self.class_list_path, 'r')
            try:
                with open(self.class_list_path, 'r') as classes_file:
                    # Do something with classes_file, e.g., read its contents
                    # content = classes_file.read()
                    print(f"Successfully opened {self.class_list_path}")
            except FileNotFoundError:
                print(f"Error: The file '{self.class_list_path}' was not found.")
            
            try:
                with codecs.open(self.class_list_path, 'r', 'utf8') as f:
                    for line in f:
                        line = line.strip()
                        if self.label_hist is None:
                            self.label_hist = [line]
                        else:
                            self.label_hist.append(line)
            except FileNotFoundError:
                print(f"Error: The file '{self.class_list_path}' was not found.")
                
            # 폴더 내 파일 목록 가져오기
            try:
                files = os.listdir(os.path.dirname(file_path))
            except FileNotFoundError:
                print(f"Error: 저장 경로가 사라짐.")
                
            # .txt 파일이 있는지 확인
            try:
                txt_files = [file for file in files if file.endswith('.txt')]
            except FileNotFoundError:
                print(f"Error: 저장 경로가 사라짐.")
                
            if txt_files:
                self.classes = []
            else:
                self.classes = self.label_hist
            
            # 현재 디렉터리에 classes.txt 파일 경로 설정
            # current_dir = os.path.dirname(os.path.realpath(file_path))
            # classes_txt_path = os.path.join(current_dir, "classes.txt")
            # 폴더 열기로 선택한 폴더에 classes.txt 생성
            classes_txt_path = class_file_path
            # 디렉터리 경로 추출
            directory = os.path.dirname(classes_txt_path)
            # 디렉터리가 없으면 생성
            if not os.path.exists(directory):
                os.makedirs(directory)
            try:
                with open(classes_txt_path, 'w', encoding='utf-8') as f:
                    if self.label_hist:
                        for class_name in self.label_hist:
                            f.write(f"{class_name}\n")
                        if not self.label_hist == ["클래스 목록 확인"]:
                            print(f"불러온 클래스 목록을 '{classes_txt_path}'에 저장했습니다.")
                        else:
                            print("\n클래스 목록 확인\n")
                    else:
                        f.write("클래스 목록 확인\n")
                        self.label_hist=["클래스 목록 확인"]
                        print("클래스 목록이 없습니다.")
            except UnicodeDecodeError:
                with open(classes_txt_path, 'w', encoding='cp949') as f:
                    if self.label_hist:
                        for class_name in self.label_hist:
                            f.write(f"{class_name}\n")
                        if not self.label_hist == ["클래스 목록 확인"]:
                            print(f"불러온 클래스 목록을 '{classes_txt_path}'에 저장했습니다.")
                        else:
                            print("\n클래스 목록 확인\n")
                    else:
                        f.write("클래스 목록 확인\n")
                        self.label_hist=["클래스 목록 확인"]
                        print("클래스 목록이 없습니다.")
            except Exception as e:
                print(f"오류: 클래스 파일을 '{classes_txt_path}'에 저장하는 중 문제가 발생했습니다: {e}")


        img_size = [image.height(), image.width(),
                    1 if image.isGrayscale() else 3]

        self.img_size = img_size

        self.verified = False
        try:
            file_path
            with open(txt_file_path, 'r', encoding='utf-8') as bnd_box_file:
                self.parse_bnd_boxes(bnd_box_file)
        except UnicodeDecodeError:
            with open(txt_file_path, 'r', encoding='cp949') as bnd_box_file:
                self.parse_bnd_boxes(bnd_box_file)
        except FileNotFoundError:
            pass
        # try:
        #self.parse_yolo_format()
        # except:
        #     pass

    def get_classes(self):
        return self.classes
        
    def get_hist(self):
        return self.label_hist
        
    def get_shapes(self):
        return self.shapes

    def add_shape(self, label, x_min, y_min, x_max, y_max, difficult):

        points = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        self.shapes.append((label, points, None, None, difficult))

    def yolo_line_to_shape(self, class_index, x_center, y_center, w, h, line_num=None):
        PLACEHOLDER = "클래스 목록 확인"
        
        try:
            idx = int(class_index)
        except Exception:
            print(f"[경고] 클래스 인덱스가 정수가 아닙니다. {line_num}번째 줄 [{class_index}]")
            idx = 0  # 안전 가드

        # 1) 정상 범위면 그대로 사용
        if 0 <= idx < len(self.classes):
            label = self.classes[idx]
        else:
            # 2) 범위를 벗어나면 "존재하는 클래스 이후만" 패딩
            print(f"[경고] 클래스 숫자가 범위를 벗어났습니다. {line_num}번째 줄 [{class_index}]")
            if idx >= len(self.classes):
                # 부족한 만큼만 PLACEHOLDER로 채움 (앞쪽은 보존)
                self.classes.extend([PLACEHOLDER] * (idx + 1 - len(self.classes)))
            # 해당 슬롯이 비어있을 일은 거의 없지만, 방어적으로 PLACEHOLDER 보장
            if not self.classes[idx]:
                self.classes[idx] = PLACEHOLDER
            label = self.classes[idx]

        x_min = max(float(x_center) - float(w) / 2, 0)
        x_max = min(float(x_center) + float(w) / 2, 1)
        y_min = max(float(y_center) - float(h) / 2, 0)
        y_max = min(float(y_center) + float(h) / 2, 1)

        x_min = round(self.img_size[1] * x_min)
        x_max = round(self.img_size[1] * x_max)
        y_min = round(self.img_size[0] * y_min)
        y_max = round(self.img_size[0] * y_max)

        return label, x_min, y_min, x_max, y_max

    def parse_yolo_format(self):
        bnd_box_file = open(self.file_path, 'r')
        for bndBox in bnd_box_file:
            class_index, x_center, y_center, w, h = bndBox.strip().split(' ')
            label, x_min, y_min, x_max, y_max = self.yolo_line_to_shape(class_index, x_center, y_center, w, h)

            # Caveat: difficult flag is discarded when saved as yolo format.
            self.add_shape(label, x_min, y_min, x_max, y_max, False)

    def parse_bnd_boxes(self, bnd_box_file):
        line_num = 0
        for bndBox in bnd_box_file:
            line_num += 1
            try:
                class_index, x_center, y_center, w, h = bndBox.strip().split(' ')
                label, x_min, y_min, x_max, y_max = self.yolo_line_to_shape(class_index, x_center, y_center, w, h, line_num)
                self.add_shape(label, x_min, y_min, x_max, y_max, False)
            except ValueError:
                print(f"[경고] txt 파일 내용이 잘못되었습니다. 무시합니다. {line_num}번째 줄 {bndBox.strip()}")
            except Exception as e:
                print(f"[경고] 바운딩 박스 처리 중 오류 발생: {e}")