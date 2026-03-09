import onnxruntime as ort
import time, os, cv2
import numpy as np
from glob import glob

pic_form = ['.jpeg','.jpg','.png','.JPEG','.JPG','.PNG']

def check_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)
    return path

def process_image(img, x32=True):
    h, w = img.shape[:2]
    # Resize changed from 1024 to 3840 (4K resolution max) for higher accuracy/detail
    if h > 3840 or w > 3840:
        scale = 3840 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
        print(f"Resized input to {w}x{h} to avoid OOM.")

    if x32: # resize image to multiple of 32s
        def to_32s(x):
            return 256 if x < 256 else x - (x % 32)
        img = cv2.resize(img, (to_32s(w), to_32s(h)), interpolation=cv2.INTER_CUBIC)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/ 127.5 - 1.0
    return img

def load_test_data(image_path):
    img0 = cv2.imread(image_path).astype(np.float32)
    img = process_image(img0)
    img = np.expand_dims(img, axis=0)
    return img, img0.shape

def save_images(images, image_path, size):
    images = (np.squeeze(images) + 1.) / 2 * 255
    images = np.clip(images, 0, 255).astype(np.uint8)
    images = cv2.resize(images, size, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(image_path, cv2.cvtColor(images, cv2.COLOR_RGB2BGR))

def Convert(input_imgs_path, output_path, onnx_path):
    check_folder(output_path)
    test_files = glob(os.path.join(input_imgs_path, '*.*'))
    test_files = [x for x in test_files if os.path.splitext(x)[-1] in pic_form]
    
    if not test_files:
        print(f"No images found in {input_imgs_path}")
        return

    # Use CPU providers explicitly
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    x_name = session.get_inputs()[0].name
    
    print(f"Starting conversion of {len(test_files)} images...")
    begin = time.time()
    for i, sample_file in enumerate(test_files):
        t = time.time()
        print(f'Loading image {i+1}/{len(test_files)}: {os.path.basename(sample_file)}')
        sample_image, shape = load_test_data(sample_file)
        image_path = os.path.join(output_path, os.path.basename(sample_file))
        print(f'Running inference...')
        fake_img = session.run(None, {x_name: sample_image})
        print(f'Saving result...')
        save_images(fake_img[0], image_path, (shape[1], shape[0]))
        print(f'Finished: {os.path.basename(sample_file)} - Inference Time: {time.time() - t:.3f} s')
    
    end = time.time()
    print(f'Total conversion time: {end-begin:.3f} s')

if __name__ == '__main__':
    onnx_file = r'pb_and_onnx_model\Shinkai_53.onnx'
    input_imgs_path = 'inputs'
    output_path = 'results_onnx'
    
    if not os.path.exists(onnx_file):
        print(f"Error: ONNX model not found at {onnx_file}")
    else:
        Convert(input_imgs_path, output_path, onnx_file)
