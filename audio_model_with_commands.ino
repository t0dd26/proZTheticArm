#include <VoiceModel_inferencing.h>
#include <PDM.h>

/***** ADD SERVO SUPPORT *****/
#include <Servo.h>
Servo myServoThumb;               // Create a servo object
static const int servoPinThumb = 1; // Pin to connect servo signal wire (adjust if needed)
Servo myServoIndex;
static const int servoPinIndex = 2; 
Servo myServoFingers;              
static const int servoPinFingers = 3; 

// Forward declarations of word functions
void handleFour();
void handleOkay();
void handlePoint();
void handleWave();
void handlePinch();
void handleGrab();

/** Audio buffers, pointers and selectors */
typedef struct {
    signed short *buffers[2];
    unsigned char buf_select;
    unsigned char buf_ready;
    unsigned int buf_count;
    unsigned int n_samples;
} inference_t;

static inference_t inference;
static volatile bool record_ready = false;
static signed short sampleBuffer[2048];
static bool debug_nn = false;  // Set this to true to see e.g. features generated from the raw signal
static int print_results = -(EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW);


static bool isInFunction = false;


/***** WORD HANDLERS *****/
void handleFour() {
    Serial.println("Four function triggered!");
    // Indicate we are in a function
    isInFunction = true;
    microphone_inference_end();
    for (int pos = 0; pos <= 180; pos += 5) {
        myServoThumb.write(pos);
        delay(50);
    }
    for (int pos = 180; pos >= 0; pos -= 5) {
        myServoThumb.write(pos);
        delay(50);
    }
    microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE);
    // Done with the function
    isInFunction = false;
}


void handleOkay() {
    Serial.println("Okay function triggered!");
    // Indicate we are in the function
    isInFunction = true;
    microphone_inference_end();
    for (int pos = 0; pos <= 180; pos += 5) {
      myServoThumb.write(pos);
      myServoIndex.write(pos);
      delay(15);
    }
    delay(500);
    for (int pos = 180; pos >= 0; pos -= 5) {
      myServoThumb.write(pos);
      myServoIndex.write(pos);
      delay(15);
    }
    goDefault();
    microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE);
    // Done with the function
    isInFunction = false;
   
}



void handlePoint() {
   Serial.println("Point function triggered!");
    // Indicate we are in the function
    isInFunction = true;
    microphone_inference_end();
    for (int pos = 0; pos <= 180; pos += 5) {
      myServoThumb.write(pos);
      myServoFingers.write(pos);
      delay(15);
    }
    delay(500);
    for (int pos = 180; pos >= 0; pos -= 5) {
      myServoThumb.write(pos);
      myServoFingers.write(pos);
      delay(15);
    }
    goDefault();
    microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE);
    // Done with the function
    isInFunction = false;
}

void handleWave() {
    Serial.println("Wave function triggered!");
    // Indicate we are in the function
    isInFunction = true;
    microphone_inference_end();
    for (int i = 0; i < 3; i += 1) {
      for (int pos = 0; pos <= 120; pos += 5) {
        myServoIndex.write(pos);
        myServoFingers.write(pos);
        delay(15);
      }
      for (int pos = 120; pos >= 0; pos -= 5) {
        myServoIndex.write(pos);
        myServoFingers.write(pos);
        delay(15);
      }
    }
    goDefault();
    microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE);
    // Done with the function
    isInFunction = false;
}

void handlePinch() {
    Serial.println("Pinch function triggered!");
    // Indicate we are in the function
    isInFunction = true;
    microphone_inference_end();
    Serial.println("Pinch function triggered!");
    for (int pos = 0; pos <= 120; pos += 5) {
      myServoThumb.write(pos);
      myServoIndex.write(pos);
      delay(15);
    }
    delay(500);
    for (int pos = 120; pos >= 0; pos -= 5) {
      myServoThumb.write(pos);
      myServoIndex.write(pos);
      delay(15);
    }
    goDefault();
    microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE);
    // Done with the function
    isInFunction = false;
}

void handleGrab() {
    Serial.println("Grab function triggered!");
    // Indicate we are in the function
    isInFunction = true;
    microphone_inference_end();
    for (int pos = 0; pos <= 100; pos += 5) {
      myServoThumb.write(pos);
      myServoIndex.write(pos);
      myServoFingers.write(pos);
      delay(15);
    }
    delay(500);
    for (int pos = 100; pos >= 0; pos -= 5) {
      myServoThumb.write(pos);
      myServoIndex.write(pos);
      myServoFingers.write(pos);
      delay(15);
    }
    goDefault();
    microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE);
    // Done with the function
    isInFunction = false;
}

static void goDefault() {
  myServoThumb.write(0);
  myServoIndex.write(0);
  myServoFingers.write(0);
}


/**
 * @brief      PDM buffer full callback
 *             Copy audio data to app buffers
 */
static void pdm_data_ready_inference_callback(void)
{
    int bytesAvailable = PDM.available();
    // read into the sample buffer
    int bytesRead = PDM.read((char *)&sampleBuffer[0], bytesAvailable);

    if ((inference.buf_ready == 0) && (record_ready == true)) {
        for(int i = 0; i < (bytesRead >> 1); i++) {
            inference.buffers[inference.buf_select][inference.buf_count++] = sampleBuffer[i];

            if (inference.buf_count >= inference.n_samples) {
                inference.buf_select ^= 1;
                inference.buf_count = 0;
                inference.buf_ready = 1;
                break;
            }
        }
    }
}


/**
 * @brief      Init inferencing struct and setup/start PDM
 *
 * @param[in]  n_samples  The n samples
 *
 * @return     { true if successful, false otherwise }
 */
static bool microphone_inference_start(uint32_t n_samples)
{
    inference.buffers[0] = (signed short *)malloc(n_samples * sizeof(signed short));
    if (inference.buffers[0] == NULL) {
        return false;
    }

    inference.buffers[1] = (signed short *)malloc(n_samples * sizeof(signed short));
    if (inference.buffers[1] == NULL) {
        ei_free(inference.buffers[0]);
        return false;
    }

    inference.buf_select = 0;
    inference.buf_count = 0;
    inference.n_samples = n_samples;
    inference.buf_ready = 0;

    // configure the data receive callback
    PDM.onReceive(&pdm_data_ready_inference_callback);

    PDM.setBufferSize(2048);
    delay(250);

    // initialize PDM with:
    // - one channel (mono mode)
    if (!PDM.begin(1, EI_CLASSIFIER_FREQUENCY)) {
        ei_printf("ERR: Failed to start PDM!");
        return false;
    }

    record_ready = true;
    return true;
}


/**
 * @brief      Wait on new data
 *
 * @return     True when finished
 */
static bool microphone_inference_record(void)
{
    bool ret = true;

    if (inference.buf_ready == 1) {
        ei_printf(
            "Error sample buffer overrun. Decrease the number of slices per model window "
            "(EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW)\n");
        ret = false;
    }

    while (inference.buf_ready == 0) {
        delay(1);
    }

    inference.buf_ready = 0;
    return ret;
}


/**
 * Get raw audio signal data
 */
static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr)
{
    numpy::int16_to_float(
        &inference.buffers[inference.buf_select ^ 1][offset],
        out_ptr,
        length
    );
    return 0;
}

/**
 * @brief      Stop PDM and release buffers
 */
static void microphone_inference_end(void)
{
    PDM.end();
    ei_free(inference.buffers[0]);
    ei_free(inference.buffers[1]);
    record_ready = false;
}

/**
 * @brief      Arduino setup function
 */
void setup()
{
    Serial.begin(115200);
    while (!Serial);  // Wait for USB connection

    Serial.println("Edge Impulse Inferencing Demo");
    Serial.println(EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW);
    // summary of inferencing settings (from model_metadata.h)
    ei_printf("Inferencing settings:\n");
    ei_printf("\tInterval: ");
    ei_printf_float((float)EI_CLASSIFIER_INTERVAL_MS);
    ei_printf(" ms.\n");
    ei_printf("\tFrame size: %d\n", EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
    ei_printf("\tSample length: %d ms.\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT / 16);
    ei_printf("\tNo. of classes: %d\n",
        sizeof(ei_classifier_inferencing_categories) /
        sizeof(ei_classifier_inferencing_categories[0])
    );

    run_classifier_init();
    if (microphone_inference_start(EI_CLASSIFIER_SLICE_SIZE) == false) {
        ei_printf("ERR: Could not allocate audio buffer (size %d), this could be due to "
                  "the window length of your model\r\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT);
        return;
    }
-----------------------------------------------------------------------

    // -------------------- SERVO Setup -------------------------------------------
    myServoThumb.attach(servoPinThumb);  // Attach the servo to pin 3 (adjust if needed)
    myServoIndex.attach(servoPinIndex);
    myServoFingers.attach(servoPinFingers);
    goDefault();
    // ----------------------------------------------------------------------------
}

/**
 * @brief      Arduino main loop. Runs the inferencing loop.
 */
void loop()
{
    bool m = microphone_inference_record();
    if (!m) {
        ei_printf("ERR: Failed to record audio...\n");
        return;
    }

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_SLICE_SIZE;
    signal.get_data = &microphone_audio_signal_get_data;
    ei_impulse_result_t result = {0};

    EI_IMPULSE_ERROR r = run_classifier_continuous(&signal, &result, debug_nn);
    if (r != EI_IMPULSE_OK) {
        ei_printf("ERR: Failed to run classifier (%d)\n", r);
        return;
    }

    if (++print_results >= (EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW)) {
        // Print the predictions
        ei_printf("Predictions ");
        ei_printf("(DSP: %d ms., Classification: %d ms., Anomaly: %d ms.)",
            result.timing.dsp, result.timing.classification, result.timing.anomaly);
        ei_printf(": \n");

        // Find which label is top
        int topIndex = 0;
        float topScore = 0.0f;
        for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
            // Print each label's probability
            ei_printf("    %s: ", result.classification[ix].label);
            ei_printf_float(result.classification[ix].value);
            ei_printf("\n");

            if (result.classification[ix].value > topScore) {
                topIndex = ix;
                topScore = result.classification[ix].value;
            }
        }

#if EI_CLASSIFIER_HAS_ANOMALY == 1
        ei_printf("    anomaly score: ");
        ei_printf_float(result.anomaly);
        ei_printf("\n");
#endif

        // -----------------------------------------------
        //   CALL WORD HANDLERS (only if not running "four")
        // -----------------------------------------------
        for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
            float val = result.classification[ix].value;
            String label = result.classification[ix].label;

            // If function is busy, skip all other triggers
            if (isInFunction) {
                break;  // Stop checking for other words
            }

            // If probability > 0.5, call the matching handler
            if (val > 0.5) {
                if (label == "four") {
                    handleFour();   // servo logic inside
                }
                else if (label == "okay") {
                    handleOkay();
                }
                else if (label == "point") {
                    handlePoint();
                }
                else if (label == "wave") {
                    handleWave();
                }
                else if (label == "pinch") {
                    handlePinch();
                }
                else if (label == "grab") {
                    handleGrab();
                }
            }
        }
        // -----------------------------------------------

        print_results = 0;
    }
}


#if !defined(EI_CLASSIFIER_SENSOR) || EI_CLASSIFIER_SENSOR != EI_CLASSIFIER_SENSOR_MICROPHONE
#error "Invalid model for current sensor."
#endif

