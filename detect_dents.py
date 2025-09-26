
import cv2
import numpy as np
import argparse
import os
from lxml import etree

def find_dents(image_path, output_dir):
    """
    Detects dents in an image using contour analysis and saves the results as an XML file.
    """
    try:
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not open or find the image at {image_path}")
            return

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Use Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dents = []
        for contour in contours:
            # Ignore small contours
            if cv2.contourArea(contour) < 100:
                continue

            # Get the convex hull of the contour
            hull = cv2.convexHull(contour, returnPoints=False)

            # Find convexity defects
            defects = cv2.convexityDefects(contour, hull)

            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    # s: start point index, e: end point index, f: farthest point index, d: approximate distance to farthest point
                    
                    # Filter defects by depth
                    if d > 1000: # This threshold may need tuning
                        start = tuple(contour[s][0])
                        end = tuple(contour[e][0])
                        far = tuple(contour[f][0])
                        
                        # Get bounding box of the defect
                        x, y, w, h = cv2.boundingRect(contour)
                        dents.append((x, y, x + w, y + h))

        if not dents:
            print("No dents found.")
            return

        # Save results to XML
        save_to_xml(image_path, image.shape, dents, output_dir)
        print(f"Detected {len(dents)} dents. Saved to XML.")

    except Exception as e:
        print(f"An error occurred: {e}")
        print("Please make sure you have opencv-python and lxml installed.")
        print("You can install them using: pip install opencv-python lxml")


def save_to_xml(image_path, image_shape, boxes, output_dir):
    """
    Saves the detected bounding boxes to an XML file in PASCAL VOC format.
    """
    image_name = os.path.basename(image_path)
    xml_path = os.path.join(output_dir, os.path.splitext(image_name)[0] + '.xml')

    root = etree.Element("annotation")
    etree.SubElement(root, "folder").text = os.path.basename(os.path.dirname(image_path))
    etree.SubElement(root, "filename").text = image_name
    etree.SubElement(root, "path").text = image_path

    source = etree.SubElement(root, "source")
    etree.SubElement(source, "database").text = "Unknown"

    size = etree.SubElement(root, "size")
    etree.SubElement(size, "width").text = str(image_shape[1])
    etree.SubElement(size, "height").text = str(image_shape[0])
    etree.SubElement(size, "depth").text = str(image_shape[2])

    etree.SubElement(root, "segmented").text = "0"

    for box in boxes:
        xmin, ymin, xmax, ymax = box
        obj = etree.SubElement(root, "object")
        etree.SubElement(obj, "name").text = "dent"
        etree.SubElement(obj, "pose").text = "Unspecified"
        etree.SubElement(obj, "truncated").text = "0"
        etree.SubElement(obj, "difficult").text = "0"
        bndbox = etree.SubElement(obj, "bndbox")
        etree.SubElement(bndbox, "xmin").text = str(xmin)
        etree.SubElement(bndbox, "ymin").text = str(ymin)
        etree.SubElement(bndbox, "xmax").text = str(xmax)
        etree.SubElement(bndbox, "ymax").text = str(ymax)

    tree = etree.ElementTree(root)
    tree.write(xml_path, pretty_print=True, xml_declaration=True, encoding='utf-8')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect dents in an image and save as XML.")
    parser.add_argument("image_path", help="Path to the input image.")
    parser.add_argument("--output_dir", help="Directory to save the XML file.", default=".")
    args = parser.parse_args()

    find_dents(args.image_path, args.output_dir)

