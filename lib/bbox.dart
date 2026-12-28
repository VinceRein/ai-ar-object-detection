import 'package:flutter/material.dart';
import 'package:yolo_flutter/descriptions.dart';

class Bbox extends StatelessWidget {
  final double x;
  final double y;
  final double width;
  final double height;
  final String label;
  final double score;
  final Color color;

  const Bbox(
    this.x,
    this.y,
    this.width,
    this.height,
    this.label,
    this.score,
    this.color, {
    super.key,
  });

  @override
  Widget build(BuildContext context) {
    final description = descriptions[label] ?? "";

    return Positioned(
      top: y - height / 2,
      left: x - width / 2,
      width: width,
      height: height,
      child: Container(
        decoration: BoxDecoration(
          border: Border.all(color: color, width: 3),
          borderRadius: const BorderRadius.all(Radius.circular(4)),
        ),
        child: Align(
          alignment: Alignment.topLeft,
          child: FittedBox(
            child: Container(
              padding: const EdgeInsets.all(4),
              color: color,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    "$label ${(score * 100).toStringAsFixed(0)}%",
                    style: const TextStyle(
                      fontWeight: FontWeight.bold,
                      fontSize: 12,
                      color: Colors.white,
                    ),
                  ),
                  if (description.isNotEmpty)
                    SizedBox(
                      width: 150,
                      child: Text(
                        description,
                        style: const TextStyle(
                          fontSize: 10,
                          color: Colors.white,
                        ),
                        maxLines: 3,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
