module compact(input clk,input [7:0] valid,output reg [27:0] mapping);
reg [7:0] mask;
reg [3:0] count;
reg [23:0] lanes;
integer b;
always @* begin
    count=0;
    lanes=0;
    for(b=0;b<8;b=b+1) begin
        if(mask[b]) begin
            lanes[count*3 +: 3]=b;
            count=count+1'b1;
        end
    end
end
always @(posedge clk) begin
    mask<=valid;
    mapping<={count,lanes};
end
endmodule
