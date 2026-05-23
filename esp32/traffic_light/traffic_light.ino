#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// ── Cấu hình WiFi ────────────────────────────────────────────────────────────
const char* WIFI_SSID     = "TEN_WIFI";
const char* WIFI_PASSWORD = "MAT_KHAU_WIFI";

// ── IP máy tính chạy AI server ───────────────────────────────────────────────
// Mở cmd → ipconfig → lấy IPv4 Address
const char* SERVER_URL = "http://192.168.1.100:8000/status";

// ── Chân GPIO ────────────────────────────────────────────────────────────────
//        R    Y    G
int NORTH[3] = {16, 17, 18};
int SOUTH[3] = {19, 21, 22};
int EAST[3]  = {25, 26, 27};
int WEST[3]  = {32, 33, 23};

// index màu
#define RED    0
#define YELLOW 1
#define GREEN  2

void setLight(int pins[3], int color) {
  digitalWrite(pins[RED],    color == RED    ? HIGH : LOW);
  digitalWrite(pins[YELLOW], color == YELLOW ? HIGH : LOW);
  digitalWrite(pins[GREEN],  color == GREEN  ? HIGH : LOW);
}

void applyState(const char* state, int pins[3]) {
  if      (strcmp(state, "green")  == 0) setLight(pins, GREEN);
  else if (strcmp(state, "yellow") == 0) setLight(pins, YELLOW);
  else                                   setLight(pins, RED);
}

void setup() {
  Serial.begin(115200);

  // Khởi tạo chân output
  int* allPins[] = {NORTH, SOUTH, EAST, WEST};
  for (int i = 0; i < 4; i++) {
    for (int c = 0; c < 3; c++) {
      pinMode(allPins[i][c], OUTPUT);
      digitalWrite(allPins[i][c], LOW);
    }
  }

  // Bật đỏ tất cả khi chờ kết nối
  setLight(NORTH, RED);
  setLight(SOUTH, RED);
  setLight(EAST,  RED);
  setLight(WEST,  RED);

  // Kết nối WiFi
  Serial.printf("Kết nối WiFi: %s\n", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.printf("\nĐã kết nối WiFi. IP: %s\n", WiFi.localIP().toString().c_str());
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Mất WiFi, đang kết nối lại...");
    WiFi.reconnect();
    delay(3000);
    return;
  }

  HTTPClient http;
  http.begin(SERVER_URL);
  http.setTimeout(2000);
  int code = http.GET();

  if (code == 200) {
    String body = http.getString();

    StaticJsonDocument<1024> doc;
    DeserializationError err = deserializeJson(doc, body);
    if (!err) {
      const char* north = doc["light_states"]["north"] | "red";
      const char* south = doc["light_states"]["south"] | "red";
      const char* east  = doc["light_states"]["east"]  | "red";
      const char* west  = doc["light_states"]["west"]  | "red";

      applyState(north, NORTH);
      applyState(south, SOUTH);
      applyState(east,  EAST);
      applyState(west,  WEST);

      Serial.printf("[%s] N:%s S:%s E:%s W:%s | còn %ds\n",
        doc["current_phase"] | "?",
        north, south, east, west,
        (int)(doc["phase_remaining"] | 0)
      );
    }
  } else {
    Serial.printf("Lỗi HTTP: %d — giữ nguyên trạng thái đèn\n", code);
  }

  http.end();
  delay(1000); // gọi mỗi 1 giây
}
