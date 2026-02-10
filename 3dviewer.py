
# region_points = [(20, 400), (1080, 400)]                                      # line counting
#region_points = [(20, 400), (1080, 400), (1080, 360), (20, 360)]  # rectangular region
# region_points = [(20, 400), (1080, 400), (1080, 360), (20, 360), (20, 400)]   # polygon region

# Video writer
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
region_points = [(1000, 0), (1100, 0), (1100, h), (1000, h)]

video_writer = cv2.VideoWriter("object_counting_output.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# Initialize object counter object
#counter = solutions.ObjectCounter(
 #   show=True,  # display the output
  #  region=region_points,  # pass region points
   # model="yolo26n.pt",  # model="yolo26n-obb.pt" for object counting with OBB model.
    #classes=[0],  # count specific classes, e.g., person and car with the COCO pretrained model.
    #show_in=True,
    # show_out=True,
    # tracker="botsort.yaml",  # choose trackers, e.g., "bytetrack.yaml"
#)

heatmap = solutions.Heatmap(
    show=True,  # display the output
    model="yolo26n.pt",  # path to the YOLO26 model file
    colormap=cv2.COLORMAP_PARULA,  # colormap of heatmap
    region=region_points,  # object counting with heatmaps, you can pass region_points
    classes=[0],  # generate heatmap for specific classes, e.g., person and car.
)

# Process video
#while cap.isOpened():
#    success, im0 = cap.read()

 #   if not success:
  #      print("Video frame is empty or processing is complete.")
   #     break

    #frame_count += 1
    #if frame_count % frame_skip != 0:
     #   continue

    #results = heatmap(im0)

    #print(results)  # access the output

    #video_writer.write(results.plot_im)  # write the processed frame.

#cap.release()
#video_writer.release()
#cv2.destroyAllWindows()  # destroy all opened windows