#ifndef SPI_PACKET_H
#define SPI_PACKET_H
#include <stdint.h>
#include <stdbool.h>
#define PACKET_LENGTH (6U)
#define CMD_HEARTBEAT (0x01U)
#define CMD_FALL (0x10U)
#define CMD_UP (0x11U)
#define CMD_SELFTEST (0x20U)
typedef struct { uint8_t cmd; uint8_t arg; uint8_t seq; } FallPacket;
uint8_t crc8_calculate(const uint8_t *data, uint16_t length);
bool decode_packet(const uint8_t *buffer, FallPacket *packet);
void encode_response(uint8_t *buffer, uint8_t state, uint8_t flags, uint8_t seq);
#endif
