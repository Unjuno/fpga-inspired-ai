module compact(input clk,input [7:0] valid,output reg [27:0] mapping);
reg [27:0] table_data[0:255];
reg [7:0] mask;
initial $readmemh("map.hex",table_data);
always @(posedge clk) begin
    mask<=valid;
    mapping<=table_data[mask];
end
endmodule
